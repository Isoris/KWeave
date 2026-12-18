"""nkmer - shared nucleotide k-mer engine (dispatch task F-C07, 2026-11-29).

Three separate layers, one shared core:
  Layer 1  spectra.py   multi-k similarity profiles and multiplicity spectra
  Layer 2  markers.py   marker incidence, specificity, resolvability (no reads)
  Layer 3  dosage.py    read counting through the cache, GC-matched single-copy normalisation, dosage estimators
Shared: core.py (exact canonical k-mers, scans), cache.py (on-disk count store), targets.py (one target interface),
settings.py (the one settings block), readers.py (read sources), fixture.py (synthetic fixture).
Nucleotides only: amino-acid k-mers belong to the multi-k protein matcher (lane L07).
"""
from .settings import Settings, PROPOSED_SETTINGS, ENGINE_VERSION, K_ROLES, default_cache_dir
from .targets import Target, TargetSet, junction_interval, read_class_definitions, CONTROL_CLASS, NEGATIVE_CLASS
from .cache import CountStore, CacheReport, CacheIntegrityError, reference_counts
from .markers import discover, Catalogue, haplotype_of
from .readers import FastxSource, BamSource, BamRecordSource, ReadPolicy, have_pysam, iter_fastx, mask_low_quality
from .dosage import (count_reads, estimate_dosage, ControlDepth, DosageResult, ESTIMATORS, identifiability,
                     mixture_estimate, mixture_design)
from .spectra import (multik_profile, profile_matrix, multiplicity_spectrum, joint_spectrum, reference_spectrum, kmer_multiset,
                      oriented_profile, signed_anchors, signed_path)
from .validation import (leave_copy_out, panel_size_sweep, leave_group_out, leave_lineage_out, holdout_design,
                         specificity_setting_impact, region_parity)
from .bamio import read_bam, write_bam, BamFormatError, read_bam_records, read_sam_text, parse_sam_line
# round F-C07b (2026-11-30)
from .stream import (scan_records, BaitSet, BaitExtractor, bait_extract, RecordStoreWriter, StoreSource, ListSource,
                     BaitContainmentError, StorePolicyError, store_manifest)
from .cramsource import CramSource, ReferenceMismatchError, RecordCountError, check_header_against_fai
from .normalise import (ControlSet, controlset_from_words, build_busco_controlset, read_busco_full_table, GC_MODELS,
                        make_gc_model, gc_diagnostics, class_support, compare_control_sets, agreement_summary)
from .depth import (DepthIntervals, DepthAccumulator, estimate_depth, w25_depth_regression, spanning_reads, kmer_depth_table)
from .panel import require_reference, rebuild, compare_states, panel_dosage, PanelReferenceError, same_coordinates
from .regions import merge_regions, regions_from_panel, read_source_table, expected_slice
from .regions import words_inside_regions, censor_outside_slice, select_records
from .depth import UnitMismatchError
from .controlsets import (filter_control_intervals, read_miniprot_gff, build_gene_controlset, build_miniprot_busco_controlset,
                          neg_control_rows, neg_absent_row, kmer_survival, attach_sample_sheet)
from .gate import (REQUIRED_CONTROLS, control_matrix, ControlLedger, ControlGateError, check_gate, fish_report)
from .cramsource import read_group_platform
from . import core, bamio, stream, normalise, depth, panel, regions, controlsets, gate
# branch review-2026-12-08 (nkmer 0.4.0): result states, default follow-up, CC-aware report, GWAS / QTL exports
from . import gate_controls, result_state, followup, report, export, maturity
from .result_state import STATES as RESULT_STATES, Params as ResultStateParams, target_metrics, assign_states, class_notes, metrics_from_catalogue
from .report import result_report, write_report, read_pedigree
from .export import export_all
# branch fix/verify-2026-12-12 (nkmer 0.4.1): export fix round of the verify pass of 12 Dec 2026; family membership loader (MRB063)
from . import membership
# 17 Dec 2026 (branch feat/crosshap-words-2026-12-17): cross-haplotype shared-word table [EXPERIMENTAL]
from . import crosshap

# nkmer 0.4.4 (branch feat/wl142-cram-gate-2026-12-18): commands gate and followup, dosage --cram (native samtools),
# export --family-membership (no counting, panel or state rule changed)
# nkmer 0.4.2 (same branch): fix round 2 after the re-verify of 12 Dec 2026 (N1-N17)
__version__ = "0.4.4"
