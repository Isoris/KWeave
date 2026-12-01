"""aamultik: multi-k (k = 2..8) exact amino-acid k-mer profiles for protein and domain matching (task F-C02).

Small function API for other lanes (stable names; record keys follow SCHEMA_VERSION):

    import sys; sys.path.insert(0, r"F:\\data\\_WL_GFC_SD_closure_2026-11-29\\L07_multik_protein_matcher\\code")
    import aamultik

    rec = aamultik.pair_similarity(seq_a, seq_b)            # flat dict: lengths, flags, <measure>_k<k>, legacy values
    tab = aamultik.score_pairs({"a": seq_a, "b": seq_b}, [("a", "b")])      # pandas table, one row per pair
    j4  = aamultik.legacy_j4_distinct_set(seq_a, seq_b)     # the one-to-one analysis measure, unchanged (M136 / W40b)

A value returned here is a sequence-similarity measure. A score alone does NOT establish orthology, and a
graph edge built from it is a similarity edge, not an orthology edge.
"""
import pandas as _pd

from .settings import SETTINGS, TOOL_VERSION, SCHEMA_VERSION, with_overrides
from .profiles import (build_profile, compare, compare_profiles, pair_measures_k, kmer_profile, encode,
                       clean_sequence, ProfileCache, PairResult, SeqProfile, KProfile, MEASURES)
from . import legacy as _legacy
from .legacy import legacy_w40b_measures, legacy_weighted_jaccard_c06

__all__ = ["SETTINGS", "TOOL_VERSION", "SCHEMA_VERSION", "with_overrides", "build_profile", "compare", "compare_profiles",
           "pair_similarity", "score_pairs", "legacy_j4_distinct_set", "legacy_w40b_measures", "legacy_weighted_jaccard_c06",
           "ProfileCache", "MEASURES"]


def legacy_j4_distinct_set(seq_a, seq_b, k=4):
    """Unweighted set Jaccard of distinct amino-acid k-mers, exactly as s1_pairs_identity_jaccard.py computes the
    stored jaccard4 (terminal '*' removed, characters as written). k = 4 is the manuscript value.
    Not a weighted score and not an orthology call."""
    return _legacy.legacy_j4_distinct_set(_legacy.legacy_prepare(seq_a), _legacy.legacy_prepare(seq_b), k)


def pair_similarity(seq_a, seq_b, id_a="A", id_b="B", settings=None):
    """One pair -> one flat dict (schema SCHEMA_VERSION): seq_a, seq_b, len_a, len_b, length_ratio, lowcomp_a,
    lowcomp_b, redundancy4_a, redundancy4_b, nonstandard_a, nonstandard_b, flags, valid_a_k<k>, valid_b_k<k> and
    for every measure in aamultik.MEASURES a column <measure>_k<k> (nan = not assessable), plus
    legacy_j4_distinct_set and legacy_j4_weighted_c06. Similarity only; not an orthology call."""
    d = compare(seq_a, seq_b, id_a, id_b, settings).flat()
    la, lb = _legacy.legacy_prepare(seq_a), _legacy.legacy_prepare(seq_b)
    d["legacy_j4_distinct_set"] = _legacy.legacy_j4_distinct_set(la, lb)
    d["legacy_j4_weighted_c06"] = _legacy.legacy_weighted_jaccard_c06(la, lb)
    d["schema"] = SCHEMA_VERSION
    return d


def score_pairs(seqs, pairs, settings=None):
    """seqs = {id: sequence}; pairs = iterable of (id_a, id_b). One row per pair, same columns as pair_similarity.
    Each sequence profile is built once. Similarity only; not an orthology call."""
    s = settings or SETTINGS
    cache = ProfileCache(seqs, s)
    rows = []
    for a, b in pairs:
        d = cache.pair(a, b).flat()
        la, lb = _legacy.legacy_prepare(seqs[a]), _legacy.legacy_prepare(seqs[b])
        d["legacy_j4_distinct_set"] = _legacy.legacy_j4_distinct_set(la, lb)
        d["legacy_j4_weighted_c06"] = _legacy.legacy_weighted_jaccard_c06(la, lb)
        d["schema"] = SCHEMA_VERSION
        rows.append(d)
    return _pd.DataFrame(rows)
