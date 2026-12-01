"""The ONE settings block of the nucleotide k-mer engine (F-C07, 2026-11-29).

Every value here is a default that the caller can override. "origin" says where the value comes from:
  existing  = already used by a pilot method card (M129 / M130) or written in a specification; kept as is
  proposal  = proposed by this implementation; NOT approved by the author; listed in the receipt as an open decision
Nothing in the engine reads a threshold from anywhere else.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict

ENGINE_VERSION = "nkmer 0.3.0 (F-C07b, 2026-11-30)"

PROPOSED_SETTINGS = {
    # name: (value, origin, note)
    "k": (31, "existing", "spec 05 section 3 baseline; M129 / M130 pilots used k = 31"),
    "k_grid": ((25, 31), "existing", "spec 05 / 29 optional sensitivity grid; k = 35 is not supported (k <= 32, one uint64)"),
    "levels": (("family", "subfamily", "locus", "copy"), "existing",
               "resolution levels, coarse to fine (spec 31 section 4); any strings may be used, e.g. R1..R7"),
    "min_regions_resolved": (3, "proposal", "addendum 2026-11-29: resolvability is decided on independent regions (tracts cut "
                             "at region_block_bp); 3 is the number of the old rule reused as a proposal, not an approved cut"),
    "region_block_bp": (150, "proposal", "a tract longer than this is cut into regions of this many start positions "
                        "(about one short-read length: closer words share reads)"),
    "historical_min_nonoverlap": (3, "existing", "M129: >= 3 non-overlapping K4 markers (S015 sweep 2 / 3 / 5); kept only as "
                                  "the historical minimum, reported beside the region rule"),
    "discordant_region_ratio": (0.5, "proposal", "a region whose value is below this fraction of the group estimate (or above "
                                "its inverse) sets the flag DISCORDANT_REGIONS (possible variant / dropout in that tract)"),
    "mixture_max_condition": (30.0, "proposal", "mixture y = A x is solved only when A has full column rank and a condition "
                              "number at most this"),
    "mixture_max_components": (60, "proposal", "largest number of copies of one group for which the mixture is attempted"),
    "separation_max_pairs": (5_000_000, "proposal", "pairwise separation of groups is skipped at a level where the shared-word "
                             "pair count exceeds this (memory only; statuses are still computed)"),
    "separation_max_rows": (200_000, "proposal", "above this many pairs of groups the separation rows are not written "
                            "(the nearest competitor still is)"),
    "min_base_quality": (0, "existing", "pilots (jellyfish on all primary reads) used no base-quality filter; > 0 masks bases "
                         "below it so that they break the k-mer window"),
    "drop_flags": (0x900, "existing", "M130 / W25: secondary and supplementary alignments are not counted"),
    "keep_duplicates": (True, "existing", "W25: duplicates INCLUDED (identical reads from different copies of a tandem array are "
                        "flagged as duplicates); False drops flag 0x400"),
    "pair_policy": ("both", "proposal", "both mates are counted as independent reads (overlapping mates count the overlap "
                    "twice, for markers and controls alike); 'first_only' counts read 1 and unpaired reads"),
    "presence_cut": (0.25, "existing", "M129 prevalence cut for a copy value (K4)"),
    "centre": ("median", "existing", "spec 05 section 4 (median of regions); M130 used a 10 % trimmed mean: centre='trimmed_mean'"),
    "trim": (0.10, "existing", "M130 trim per side, used only when centre='trimmed_mean'"),
    "control_expected_ref_count": (1, "existing", "spec 05 section 3.4: one occurrence per haploid reference"),
    "control_include_zeros": (True, "existing", "closure note 39: sensitivity 'zeros included'; run both and compare"),
    "homopolymer_flag_run": (12, "proposal", "flag a k-mer with a single-base run of at least this length"),
    "low_complexity_max_dimers": (5, "proposal", "flag a k-mer with at most this many distinct overlapping 2-mers"),
    "extreme_gc_margin": (3, "proposal", "flag GC count <= margin or >= k - margin (flag only, never a rejection)"),
    "reject_flags": (("homopolymer", "low_complexity"), "proposal", "quality flags that remove a marker from direct estimates"),
    "gc_min_controls_per_bin": (10, "proposal", "minimum control k-mers in an exact GC-count bin"),
    "gc_bin_window_max": (3, "proposal", "widest +- window of neighbouring GC bins before the global fallback"),
    "control_holdout_every": (5, "proposal", "every n-th control target (sorted by id) is held out to check the normaliser; 0 = none"),
    "min_control_depth": (5.0, "proposal", "control depth below this sets the LOW_DEPTH flag"),
    "estimator_by_target_type": ({"repeat_unit": "direct_q", "gene": "assembly_ratio", "sd_block": "assembly_ratio"},
                                 "proposal", "default group estimator per target type; a target's own 'estimator' field wins"),
    "default_group_estimator": ("assembly_ratio", "proposal", "group estimator for a target type not listed above"),
    "scan_chunk_bp": (1_000_000, "proposal", "reference scan chunk (memory / speed only; no effect on results)"),
    "read_batch_bp": (1_000_000, "proposal", "read batch size (memory / speed only; no effect on results; W35 used 8 Mb)"),
    "threads": (0, "proposal", "threads for chunk scans; 0 = min(8, CPU count); no effect on results"),
    # ---- round F-C07b (2026-11-30). Specificity screen: the two defaults below are OPEN AUTHOR DECISIONS and are
    # unchanged (zero tolerance; low-complexity filter on = reject_flags above). They are named so that a panel can
    # be reported under each setting (validation.specificity_setting_impact); never change a default silently.
    "offtarget_max_occurrences": (0, "proposal", "PROPOSAL setting, default = zero tolerance (behaviour unchanged): a word "
                                  "with more genome off-target occurrences than this in its background is rejected"),
    "offtarget_max_fraction": (0.0, "proposal", "PROPOSAL setting, default 0 (unchanged): alternative leakage tolerance, "
                               "off-target occurrences / (on-target + off-target occurrences); a word passes when either "
                               "the count or the fraction rule holds"),
    "competitor_max_occurrences": (0, "proposal", "PROPOSAL setting, default = zero tolerance: occurrences inside loci of "
                                   "ANOTHER class / group (context rows with context_of) allowed before the word is "
                                   "rejected with reason competitor:<label>"),
    "competitor_max_fraction": (0.0, "proposal", "PROPOSAL setting, default 0: competitor occurrences / (on-target + "
                                "competitor occurrences)"),
    "require_flags": (0, "existing", "read policy: only records with all these flag bits (0x400 = a duplicates-only "
                      "stream, so that duplicates-in = non-duplicate + duplicates-only can be cached); 0 = no requirement"),
    "depth_window_bp": (200, "proposal", "K6 depth: targets and control intervals are cut into windows of about this "
                        "length (the pilot's control windows were 200 bp)"),
    "depth_gc_classes": (50, "proposal", "K6 depth: GC class of a window = round(GC fraction x this) (classes of 0.02)"),
    "depth_min_callable": (0.5, "proposal", "K6 depth: a window with less than this share of A/C/G/T (N-masked) is not used"),
    "depth_min_mapq": ((1, 20), "existing", "K6 depth: MAPQ thresholds written side by side with the 'MAPQ 0 included' value: "
                       ">= 1 = 'MAPQ 0 excluded'; >= 20 = the q20 column of the earlier depth analyses (U1b bedcov, W35 K6)"),
    "control_centre": ("median", "existing", "centre of the control counts of a GC bin in estimate_dosage / ControlDepth: 'median' "
                       "(spec 05 section 4; coarse at about 6 counts per word) or 'trimmed_mean' (the W25 / U1d rule). OPEN "
                       "AUTHOR DECISION which is of record: the default is unchanged and every output row names the centre used"),
    "control_trim_top": (0.005, "existing", "top share dropped before the mean when control_centre = 'trimmed_mean' (W25: 0.5 %)"),
    "single_number_control_set": ("", "proposal", "PROPOSAL, empty by default: both control sets are of record side by side (author, "
                                  "30 Nov); if ONE number is needed downstream, the control set named here is taken, and the row says so"),
    "depth_min_controls_per_class": (20, "proposal", "K6 depth: a GC class is used with at least this many control "
                                     "windows (the historical k-mer rule used 200 control WORDS per class)"),
    "depth_trim_top": (0.005, "existing", "W25 k-mer rule carried to depth windows: drop the top 0.5 % of the control "
                       "values of a GC class before the mean; zeros kept"),
    "depth_bootstrap_draws": (200, "proposal", "K6 depth: bootstrap draws over control windows for the dispersion"),
    "parity_min_recovered": (0.99, "proposal", "PROPOSED acceptance criterion (author decides): region mode may replace "
                             "full decode for a target when at least this share of target-word and control-word counts "
                             "is recovered on the three-fish parity"),
    "parity_max_estimate_change": (0.01, "proposal", "PROPOSED acceptance criterion: and the estimate changes by less "
                                   "than this (relative)"),
    "gate_allow_not_tested": ({}, "existing", "fix round F-C07c (review D1): {control_id: reason} of required controls that may be "
                              "NOT_TESTED in a production call without failing the gate. EMPTY by default: every NOT_TESTED "
                              "control fails the gate; only the author fills this list"),
    "depth_mapq255_counts_as_high": (False, "proposal", "K6 depth: MAPQ 255 = 'mapping quality not available' (SAM spec); "
                                     "False = counted only in the 'MAPQ0_included' column, never as >= 1 or >= 20"),
    "default_cache_dir": (r"D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\cache", "proposal",
                          "used only when neither --cache-dir nor NKMER_CACHE is given; never on F:"),
}


@dataclass
class Settings:
    k: int = PROPOSED_SETTINGS["k"][0]
    levels: tuple = PROPOSED_SETTINGS["levels"][0]
    min_regions_resolved: int = PROPOSED_SETTINGS["min_regions_resolved"][0]
    region_block_bp: int = PROPOSED_SETTINGS["region_block_bp"][0]
    historical_min_nonoverlap: int = PROPOSED_SETTINGS["historical_min_nonoverlap"][0]
    discordant_region_ratio: float = PROPOSED_SETTINGS["discordant_region_ratio"][0]
    mixture_max_condition: float = PROPOSED_SETTINGS["mixture_max_condition"][0]
    mixture_max_components: int = PROPOSED_SETTINGS["mixture_max_components"][0]
    separation_max_pairs: int = PROPOSED_SETTINGS["separation_max_pairs"][0]
    separation_max_rows: int = PROPOSED_SETTINGS["separation_max_rows"][0]
    min_base_quality: int = PROPOSED_SETTINGS["min_base_quality"][0]
    drop_flags: int = PROPOSED_SETTINGS["drop_flags"][0]
    keep_duplicates: bool = PROPOSED_SETTINGS["keep_duplicates"][0]
    pair_policy: str = PROPOSED_SETTINGS["pair_policy"][0]
    presence_cut: float = PROPOSED_SETTINGS["presence_cut"][0]
    centre: str = PROPOSED_SETTINGS["centre"][0]
    trim: float = PROPOSED_SETTINGS["trim"][0]
    control_expected_ref_count: int = PROPOSED_SETTINGS["control_expected_ref_count"][0]
    control_include_zeros: bool = PROPOSED_SETTINGS["control_include_zeros"][0]
    homopolymer_flag_run: int = PROPOSED_SETTINGS["homopolymer_flag_run"][0]
    low_complexity_max_dimers: int = PROPOSED_SETTINGS["low_complexity_max_dimers"][0]
    extreme_gc_margin: int = PROPOSED_SETTINGS["extreme_gc_margin"][0]
    reject_flags: tuple = PROPOSED_SETTINGS["reject_flags"][0]
    gc_min_controls_per_bin: int = PROPOSED_SETTINGS["gc_min_controls_per_bin"][0]
    gc_bin_window_max: int = PROPOSED_SETTINGS["gc_bin_window_max"][0]
    control_holdout_every: int = PROPOSED_SETTINGS["control_holdout_every"][0]
    min_control_depth: float = PROPOSED_SETTINGS["min_control_depth"][0]
    estimator_by_target_type: dict = field(default_factory=lambda: dict(PROPOSED_SETTINGS["estimator_by_target_type"][0]))
    default_group_estimator: str = PROPOSED_SETTINGS["default_group_estimator"][0]
    scan_chunk_bp: int = PROPOSED_SETTINGS["scan_chunk_bp"][0]
    read_batch_bp: int = PROPOSED_SETTINGS["read_batch_bp"][0]
    threads: int = PROPOSED_SETTINGS["threads"][0]
    offtarget_max_occurrences: int = PROPOSED_SETTINGS["offtarget_max_occurrences"][0]
    offtarget_max_fraction: float = PROPOSED_SETTINGS["offtarget_max_fraction"][0]
    competitor_max_occurrences: int = PROPOSED_SETTINGS["competitor_max_occurrences"][0]
    competitor_max_fraction: float = PROPOSED_SETTINGS["competitor_max_fraction"][0]
    require_flags: int = PROPOSED_SETTINGS["require_flags"][0]
    depth_window_bp: int = PROPOSED_SETTINGS["depth_window_bp"][0]
    depth_gc_classes: int = PROPOSED_SETTINGS["depth_gc_classes"][0]
    depth_min_callable: float = PROPOSED_SETTINGS["depth_min_callable"][0]
    depth_min_mapq: tuple = PROPOSED_SETTINGS["depth_min_mapq"][0]
    control_centre: str = PROPOSED_SETTINGS["control_centre"][0]
    control_trim_top: float = PROPOSED_SETTINGS["control_trim_top"][0]
    single_number_control_set: str = PROPOSED_SETTINGS["single_number_control_set"][0]
    depth_min_controls_per_class: int = PROPOSED_SETTINGS["depth_min_controls_per_class"][0]
    depth_trim_top: float = PROPOSED_SETTINGS["depth_trim_top"][0]
    depth_bootstrap_draws: int = PROPOSED_SETTINGS["depth_bootstrap_draws"][0]
    parity_min_recovered: float = PROPOSED_SETTINGS["parity_min_recovered"][0]
    parity_max_estimate_change: float = PROPOSED_SETTINGS["parity_max_estimate_change"][0]
    gate_allow_not_tested: dict = field(default_factory=lambda: dict(PROPOSED_SETTINGS["gate_allow_not_tested"][0]))
    depth_mapq255_counts_as_high: bool = PROPOSED_SETTINGS["depth_mapq255_counts_as_high"][0]

    def as_dict(self):
        d = asdict(self)
        d["levels"] = list(self.levels)
        d["reject_flags"] = list(self.reject_flags)
        d["depth_min_mapq"] = list(self.depth_min_mapq) if not isinstance(self.depth_min_mapq, int) else [self.depth_min_mapq]
        return d


def default_cache_dir():
    """Cache directory when the caller gives none: NKMER_CACHE, else the D: default of the settings block."""
    return os.environ.get("NKMER_CACHE") or PROPOSED_SETTINGS["default_cache_dir"][0]


# K-roles of method card M129 (W35) and their M130 (U1d) equivalents. A K-role is a label on a target or marker
# (column k_role); it is NOT a biological target class and the engine never derives a role by itself.
K_ROLES = {
    "K1": "unique conserved flank (local normalisation) - M129",
    "K2": "cluster-specific multicopy (total locus dosage) - M129; M130 'core' = K2 restricted to one SD group",
    "K3": "subfamily / HOG-N8 group (dosage of one evolutionary group) - M129",
    "K4": "copy-specific within species (presence of one assembled copy) - M129; M130 'copy'",
    "K5": "junction (a structural configuration) - M129; M130 'junction_ref' / 'junction_tandem'",
    "K6": "depth fallback (mapped read depth over gene bodies / single-copy genes) - M129 (U1b); not a k-mer method",
}
