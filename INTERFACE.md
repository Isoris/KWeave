# KWeave interface (for the integration lane WL90)

State: branch `review-2026-12-08`, `nkmer` 0.4.0, `aamultik` (no version string). Written 8 Dec 2026.
This file is the contract of what KWeave reads and writes: files, columns, identifiers, coordinates and their base.
User guide: `MANUAL.md`. Rules and definitions: `SPEC.md`.

## 1. What KWeave is in the suite

| Engine | Input | Output | Used by |
|---|---|---|---|
| `nkmer` (nucleotide k-mers, k <= 32, default 31) | a target table (copies with levels), a reference FASTA, read sets (FASTQ / BAM; CRAM through `samtools`) or stored count arrays | marker catalogue, k-mer dosage per fish x level x group, result state per fish x target, follow-up tables, CC-aware report, GWAS / QTL exports | population read analysis; HOGweave copy recovery (per-copy / per-group dosage) |
| `aamultik` (amino-acid multi-k, k = 2-8) | protein / domain FASTA, pair or candidate tables | pair profiles, candidate rankings, six-frame candidates, one-to-one synteny tables | HOGweave (protein / domain similarity edges) |

KWeave does not group gene copies. Groups (family, subfamily, locus, HOG, cluster) arrive as columns of the target table;
`nkmer` measures them. A k-mer score is a similarity or containment measure and a dosage is not a copy number.

## 2. Identifiers

| Identifier | Scheme | Where |
|---|---|---|
| fish | `sample` in every engine table = **fish ID = SRA sample name** (the full id, e.g. `CGA###`, never a bare number). Exports name the column `fish_id`. | all per-fish tables |
| copy | `target_id`: plain unique string, the copy id of the copy catalogue (HOGweave joins on this string). | target table, catalogue, estimates (`level` = finest level, `group` = the id) |
| group | a value of a level column of the target table (`family`, `subfamily`, `locus`, or any other name such as a HOG id column). Levels are ordered coarse to fine; the finest defaults to `target_id`. | estimates: `level`, `group` |
| word class / word set | `target_class` of a panel; in frozen-panel runs the state rows use `target` = `<family>\|<word set>` (e.g. `aerolysin_like\|Gar_words`). | state rows |
| word (k-mer) | `kmer` = the canonical k-long string (the smaller of the word and its reverse complement); `kmer_int` = its 2-bit integer (uint64; in memory and `.npy` only). | marker tables, count arrays |
| panel | `panel_version` (hash of targets + settings + reference sha256) in `run_manifest.json`; bound to the reference by sha256. | catalogue, manifests |
| **feature** (exports) | `feature_id = <feature_level>:<native id>`; whitespace, `;`, `,`, `=` are replaced by `_`. `feature_level` = `word_set`, or the level name of the target table (`copy`, `locus`, `subfamily`, `family`, ...). Examples: `word_set:aerolysin_like\|Gar_words`, `copy:LOC000000001`, `family:TRIM16_like`. | every export file; VCF `ID` |
| set | `<set_type>:<value>` with set_type in `gene`, `domain`, `cluster`, `hog`, `family`, `inversion`, `satellite_array`; or a parent `feature_id`. | set files |
| control | C01-C19 (`nkmer control-matrix`). | gate tables |
| protein / pair (`aamultik`) | sequence ids = FASTA record ids; `pair_id` = given, else `<seq_a>__<seq_b>`; `query_id`, `candidate_id`, `family`. | `pair_*.tsv`, `candidate_rankings.tsv` |

Proposal for the shared WL90 scheme: keep `<level>:<native id>` as the feature id of every tool, with the native id
unchanged, and give links in the annotation columns `parent_feature_id`, `gene`, `domain`, `cluster`, `hog`, `family`,
`inversion`, `satellite_array`. KWeave fills these columns from what it is given; it does not compute them.

## 3. Coordinates

| Object | Base | Note |
|---|---|---|
| target table `contig`, `start0`, `end` | **0-based, half-open** `[start0, end)` | interval length must equal the sequence length |
| `core.fetch(path, fai, contig, start, end)` | 0-based, half-open | |
| word positions `pos0`, `anchor_pos0`, `first_pos0` | 0-based start of the word | the word covers `[pos0, pos0 + k)` |
| read records (`bamio`, `stream`) `pos0` | 0-based leftmost reference position, -1 when unplaced | reference end is exclusive |
| junction interval `targets.junction_interval(pos0, k)` | `[pos0 - (k-1), pos0 + (k-1))`, 0-based half-open | every word inside spans the boundary between `pos0 - 1` and `pos0` |
| follow-up tiles `tile_start0`, `tile_end`; runs and intervals `run_start0`, `run_end`; breakpoint bounds | 0-based, half-open | `left_breakpoint` = 0-based exclusive end of the left flank; `right_breakpoint` = 0-based start of the right flank |
| exclusion BED | BED (0-based, half-open) | |
| BUSCO full table (control sets) | 1-based inclusive, as BUSCO writes it | converted on reading |
| export `feature_annotation.tsv` `start0`, `end` | **0-based, half-open** | |
| export VCF `POS`, `INFO/END` | 1-based: `POS = start0 + 1`, `END = end` | header line `##kweave_coordinates` states it |
| regenie set list position | 1-based (`start0 + 1` of the first member) | |
| `aamultik` six-frame `start0`, `end0` | 0-based, half-open on the DNA window | |
| `otosynteny` gene spans | 1-based closed (annotation), tested against 0-based half-open gap lists | internal conversion in `otosynteny/core.py` |

The reference frame of a run is named in the manifest (`reference_sha256`, `assembly_version`). Coordinates of read
records are in the frame the reads were aligned to; panel coordinates are in the frame of the panel reference. A panel is
refused when its reference sha256 differs from the approved one.

## 4. Inputs

### 4.1 `nkmer`

| Input | Format | Required columns / content |
|---|---|---|
| target table | TSV (`target_definitions/TARGET_TABLE_TEMPLATE.tsv`) | `target_id`, `target_type` (`repeat_unit`, `gene`, `sd_block`, `junction`, `control`, `negative`, `context`, ...), `target_class` (`SINGLE_COPY` = control, `NEGATIVE` = NEG- words), then `contig`, `start0`, `end` or `seq_id`; optional `strand`, `haplotype`, `estimator`, `k_role`, `hypothetical`, `context_of`, `no_copy_matching`; every other column is a **level** |
| reference | FASTA + `.fai` | contig names as in the read alignments |
| read sets | FASTQ / FASTA (`.gz`), BAM (own reader), CRAM / BAM through `samtools view` (`CramSource`) | `ReadPolicy`: minimum base quality, drop flags (default 0x900), duplicates kept, pair policy |
| stored counts | `.npy` arrays aligned to the word union + count cache manifests | reused; a word is counted once per source and policy |
| frozen panel words | DataFrame / TSV: `kmer_int` or `kmer`, `word_class`, `multiplicity`, optional `pos0`, `gc_count` | `panel.panel_dosage`, `result_state.target_metrics` |
| control sets | `{name: (gc_count array, count array)}` | single-copy control words of the same fish |
| metrics table (`nkmer states --metrics`) | TSV of `result_state.target_metrics` / `metrics_from_catalogue` rows | section 5.2 |
| depth table (optional) | TSV: `sample`, `target`, `depth_estimate` | same unit as the dosage |
| junction table (optional) | TSV: `sample`, `target`, `junction_n_words`, `junction_share_words_seen`, `junction_dosage` | |
| pedigree / fish table (optional) | TSV: fish column (`sample`, `fish_id`, `fish ID`, `fish`, `sample_id`), family (`broodstock_family`, `family`, `family_id`), component (`network_component`, `CC`, `cc`, `component`, `pedigree_component`), `population` (`population`, `broodstock_population`, `pop`); optional `father_id`, `mother_id`, `sex` | looked up, never inferred |
| feature annotation (optional) | TSV: `feature_id` or `feature_level` + `native_id`; `contig`, `start0`, `end`; optional `strand`, `haplotype`, `parent_feature_id`, `gene`, `domain`, `cluster`, `hog`, `family`, `inversion`, `satellite_array` | default: built from the target table |
| follow-up inputs | Python: `followup_plan(targets, reference, count_in_reference)` before the counting pass; then `tile_counts`, `records`, `control_depth` per fish | the follow-up needs the counting pass; the report never opens a read set by itself |

### 4.2 `aamultik`

Protein / domain FASTA (`--fasta`), pair table (`seq_a`, `seq_b`, optional `pair_id`, `seq_type`, `family`), reference
pairs (`pair_id`, `seq_a`, `seq_b`, `label`, `label_class`, `family_a`, `family_b`, `seq_type`, `evidence`), candidates
(`query_id`, `candidate_id`, `family`, `seq_type`, optional `is_true`), six-frame cases (`query_id`, `window_id`).

## 5. Outputs

### 5.1 `nkmer discover` / `dosage` (unchanged since 0.3.0)

`marker_candidates.tsv`, `marker_copy_incidence.tsv`, `marker_occurrences.tsv`, `resolvability.tsv`, `separation.tsv`,
`target_resolution.tsv`, `exclusion_impact.tsv`, `marker_panel.tsv`, `marker_panel.fa`, `targets.tsv`,
`targets_sequences.fa`, `run_manifest.json`; per run `sample_copy_estimates.tsv` (`sample`, `level`, `group`,
`estimator`, `estimate`, `scale`, `n_members_reference`, `n_markers_*`, `n_regions`, `control_depth_global`, `status`,
`qc_flags`, `note`), `marker_counts.tsv`, `control_depth.tsv`, `mixture_components.tsv`.

### 5.2 Result states (new in 0.4.0; written by `dosage` by default and by `states`)

`RESULT_STATE_per_fish_x_target.tsv`, one row per fish x target:

| Column | Meaning |
|---|---|
| `sample`, `target`, `policy` | fish ID; word class, or `<level>:<group>` on the catalogue path (then also `level`, `group`); read policy |
| `unit`, `n_units_reference` | unit name and units of the target in the reference |
| `n_words_testable`, `count_sum`, `expected_count_at_reference_dosage`, `expected_count_one_unit`, `share_words_seen` | counts behind the state |
| `dosage_estimate`, `dosage_upper_bound_95` | estimate in units; one-sided 95 % Poisson upper bound |
| `NEG_n_words`, `NEG_share_words_seen`, `NEG_floor_count_p99`, `NEG_floor_dosage_p99` | NEG- floor of the fish |
| `control_depth`, `n_controls`, `sample_checks_caller`, `sample_checks_caller_pass` | fish side |
| `cohort_median_dosage`, `dosage_over_cohort_median`, `n_other_reference_targets`, `n_other_reference_targets_within_range` | cohort side |
| `depth_estimate`, `junction_n_words`, `junction_share_words_seen`, `junction_dosage` | optional evidence |
| `result_state` | `DOSAGE_ESTIMATED`, `LOW_RELATIVE_TO_COHORT`, `LOW_SIGNAL`, `NOT_FOUND`, `NOT_FOUND_JUNCTION_SUPPORTED`, `NOT_TESTABLE` |
| `state_flags` | `;`-separated: `FEWER_THAN_<n>_TESTABLE_WORDS`, `EXPECTED_COUNT_OF_ONE_UNIT_TOO_SMALL`, `NEG_FLOOR_NOT_BELOW_LOW_CUT`, `CLASS_COHORT_MEDIAN_BELOW_LOW_CUT`, `KMER_AT_FLOOR_DEPTH_ABOVE_CUT`, `DEPTH_NOT_AVAILABLE`, `JUNCTION_WORDS_NOT_COUNTED`, `JUNCTION_WORDS_COUNTED_NOT_AT_CONTROL_DOSAGE`, `CONTROL_DEPTH_BELOW_FLOOR`, `SAMPLE_CONTROL_FAILED`, `OTHER_TARGETS_NOT_IN_RANGE` |
| `result_text` | sentence for a report ("not found: dosage < x ...") |

Also: `RESULT_STATE_class_notes_per_target.tsv` (cohort median, fish per state, class-level note),
`RESULT_STATE_summary_target_x_state.tsv`, `CC_REPORT_flagged_fish_x_target.tsv` (family and component of every flagged
row, `family_sharing` such as `FA: 3 of 4 NOT_FOUND; 3 of 4 flagged`, members, within-family dosage),
`FOLLOWUP_trigger_table.tsv`, `FOLLOWUP_not_followed.tsv` (every row in a trigger state that was not followed, with the
reason), and with follow-up inputs `FOLLOWUP_tile_profiles.tsv`, `FOLLOWUP_not_covered_runs.tsv`,
`FOLLOWUP_not_covered_intervals.tsv` (`interval_state` `FOLLOWED` / `NOT_DECIDABLE_AT_DEPTH`, chance columns,
`low_tested_density`), `FOLLOWUP_junction_rows.tsv`, `FOLLOWUP_junction_words.tsv`, `FOLLOWUP_clip_clusters.tsv`,
`FOLLOWUP_per_copy_words.tsv`; `RESULT_REPORT_parameters.json` (every threshold used).

### 5.3 Gate (controls C01-C19)

`gate.gate_table` rows per control: `control_id`, `gate_state` (`PASS`, `PASS_REPORTED`, `FAIL_RULE`,
`FAIL_NOT_TESTED`, `ALLOWED_NOT_TESTED`), `call_gate`. A result state and a gate state answer different questions
(SPEC section 4).

### 5.4 `aamultik`

`pair_profiles.tsv` (one row per pair and k), `pair_summary.tsv`, `legacy_j4.tsv`, `reference_pairs.tsv`,
`reference_vectors.tsv`, `reference_profiles.tsv`, `family_splits.tsv`, `candidate_rankings.tsv` (`method`, `query_id`,
`candidate_id`, `rank`, `score`, `margin_to_next`, `ambiguity`, ...), `changed_matches.tsv`,
`benchmark_comparison.tsv`, `sixframe_candidates.tsv`, `run_manifest_<command>.json` (`input_kind` = `fixture` or `user`).

## 6. EXPORTS (GWAS / QTL / breeding)

Written by `nkmer dosage` (folder `export/`), `nkmer states`, `nkmer export`, or `nkmer.export.export_all(...)`.
One row = one fish x one feature, at every level the run measured. Group-level features (family, cluster, locus) are the
engine's own group-level estimates; the export does not sum copy rows into groups.

| File | Content |
|---|---|
| `dosage_long.tsv` | the complete table; columns below |
| `dosage_matrix.tsv` | features x fish, value or `NA` |
| `state_matrix.tsv` | features x fish, the state |
| `dosage.vcf` | VCF 4.3, one record per feature with coordinates on one contig |
| `vcf_not_exported.tsv` | features without a single interval, with the reason (they are in the long table) |
| `feature_annotation.tsv` | `feature_id`, `feature_level`, `native_id`, `contig`, `start0`, `end`, `strand`, `haplotype`, `n_contigs`, `parent_feature_id`, `gene`, `domain`, `cluster`, `hog`, `family`, `inversion`, `satellite_array`, `unit`, `n_units_reference`, `n_words`, `k`, `estimator`, `value_type`, `panel_version`, `assembly_version`, `source_tool` |
| `covariates.tsv` | per fish: `fish_id`, `broodstock_family`, `network_component`, `population`, `n_features`, `n_features_with_value`, `control_depth`, `n_<state>` per state, `n_controls`, `sample_checks_caller`, `sample_checks_caller_pass` |
| `samples.fam` | PLINK `.fam`: family, fish, father, mother (0 unless given), sex, phenotype -9 |
| `group_summary.tsv` | per feature x group, `group_type` in `all`, `broodstock_family`, `network_component`, `population`: `n_fish`, `n_with_value`, `n_not_found_class`, `n_tested`, shares, dosage mean / median / min / max / sd, `n_<state>` |
| `fixed_differences.tsv` | per feature x ordered pair of groups: `found_in_a_not_found_in_b` (every tested fish of A has a value, every tested fish of B is in a not-found state, >= `min_fish` tested fish each, default 3); with `--dosage-ranges` also `dosage_ranges_disjoint_a_above_b` |
| `feature_sets.tsv`, `sets_plink.set`, `sets_regenie.setlist.tsv`, `sets_regenie.anno.tsv`, `sets_regenie.masks.tsv` | feature -> set (gene, domain, cluster, HOG, family, inversion, satellite array, parent) for aggregation tests; ids are the VCF ids |
| `EXPORT_MANIFEST.json` | counts of rows, values, missing rows, VCF records, states, coordinate statement |

`dosage_long.tsv` columns: `fish_id`, `feature_id`, `feature_level`, `native_id`, `value`, `value_type`
(`kmer_dosage_estimate`), `unit`, `estimator`, `state`, `quality` (`PASS`, `FLAGGED`, `MISSING`), `missing_reason`,
`upper_bound_95`, `estimate_before_state`, `flags`, `control_depth`, `policy`, `source_tool`.

VCF: `REF` = `N`, `ALT` = `<KDOS>`, `ID` = `feature_id`; INFO `END`, `LEVEL`, `UNIT`, `NUNITS`, `NS`, `PARENT` and the
link columns in upper case; FORMAT `DS:UB:ST:EST:FT` = dosage estimate, one-sided 95 % upper bound (not-found rows),
state, estimator, `PASS` / flags / reason. Sample columns = fish IDs.

Rules of the export:

1. A value is a k-mer dosage estimate in assembled-unit equivalents. It is not a copy number and not a diploid
   alternate-allele dosage (it is not bounded by 2); do not load `DS` as a genotype dosage.
2. `NOT_FOUND`, `NOT_FOUND_JUNCTION_SUPPORTED`, `LOW_SIGNAL` and `NOT_TESTABLE` rows are **missing with the reason**:
   `value` = `NA` (VCF `.`), `missing_reason` = the state. They are never 0. The engine's number stays in
   `estimate_before_state`. `export.check_long` refuses a table that breaks this.
3. `DOSAGE_ESTIMATED` and `LOW_RELATIVE_TO_COHORT` rows carry a value.
4. Rows of `sample_copy_estimates.tsv` carry a value when `status` starts with `ESTIMATED` or `DETECTED`; every other
   status (`NOT_DETECTED`, `UNRESOLVED`, `NOT_COUNTED`, ...) is missing with the status as reason.
5. Family, component (CC) and population are looked up in the pedigree table; a fish that is not there reads
   `not in pedigree table`.
6. `group_summary` and `fixed_differences` are counts over the fish of the table (sample level), with n in every row.

What KWeave does not write: PLINK `.bed` / `.bim` (a dosage estimate is not a biallelic genotype; `.fam` and the set
files are written), variant calls, domain coordinates (it passes a `domain` column through when the annotation has one).

## 7. Working with the other tools

| Partner | Join |
|---|---|
| HOGweave | `target_id` = copy id; HOG / OG / family ids as level columns of the target table, or as `hog` / `family` / `cluster` columns of the feature annotation. HOGweave imports `aamultik` from `lanes/L07_multik_protein_matcher/code` (sibling folder name kept). |
| BroodLink / pedigree | the fish table (section 4.1): fish ID, family, component (CC), population, optional parents |
| ArchWeave / SD pipeline / SatChain | `cluster`, `inversion`, `satellite_array` columns of the feature annotation; intervals 0-based half-open |
| WeaveSuite wrapper | CLI: `python nkmer_cli.py <command>`, `python multik.py <command>`; Python: `import nkmer`; every command resolves its own paths and prints them |

## 8. Versions and compatibility

`nkmer.__version__` = 0.4.0. `ENGINE_VERSION` (written into count caches and panel manifests) stays
`nkmer 0.3.0 (F-C07b, 2026-11-30)`: counting and panels are unchanged, so stored counts and panels stay valid.
Breaks against 0.3.0 are listed in `CHANGES.md` (default outputs of `dosage`; label split of `LOW_SIGNAL`; C11 rule).

## 9. Maturity field

Every step, export file, report table and CLI command carries exactly one label: `[TESTED]`, `[EXPERIMENTAL]`,
`[METHOD NOT YET CORRECT]` (definitions and the full table: `SPEC.md` section 12).

| Where | Field |
|---|---|
| `docs/MATURITY.tsv` | columns `key` (`step:` / `export:` / `report_table:` / `cli:` / `feature:` + name), `kind`, `name`, `maturity`, `reason` |
| `EXPORT_MANIFEST.json` | `maturity`: `{file key: label}` for every file of the export; `maturity_reason` for the files that are not `[TESTED]` |
| `RESULT_REPORT_parameters.json` | `maturity`: `{report table: label}`; `maturity_steps`: `{step: label}` of the state and follow-up steps |
| `dosage.vcf` | header line `##kweave_maturity=<label> <reason>` |
| CLI stdout | `[maturity] cli:<command>: <label> <reason>` at the start of every command |
| Python | `nkmer.maturity.label(key)`, `.table()`, `.announce(key)`; `MethodNotYetCorrectWarning` at run time for `[METHOD NOT YET CORRECT]` |

Exports:

| Item | Maturity | Basis |
|---|---|---|
| `export:long` | [TESTED] | planted states: values, missing-with-reason, never 0 (tests/test_export.py) |
| `export:matrix` | [TESTED] | pivot of the long table; planted test |
| `export:state_matrix` | [TESTED] | pivot of the long table; planted test |
| `export:annotation` | [TESTED] | coordinates, parents and links from a target table with known answers |
| `export:covariates` | [TESTED] | fake pedigree with known answers |
| `export:fam` | [TESTED] | known-answer lines; parents only when the pedigree table gives them |
| `export:group_summary` | [TESTED] | planted families with known counts |
| `export:fixed_differences` | [EXPERIMENTAL] | found / not-found rows pass planted POS- and NEG- cases, but the min_fish default (3) is a chosen value and the table is a sample-level description, not a population test; the optional dosage-range rows are met by sampling in small groups |
| `export:vcf` | [EXPERIMENTAL] | content checked field by field in a planted test; the file has not been read by an independent parser (bcftools, PLINK) and <KDOS> with an unbounded DS is not a standard record |
| `export:vcf_not_exported` | [TESTED] | planted feature without coordinates is listed with the reason |
| `export:feature_sets` | [TESTED] | long set table from the annotation links; planted test |
| `export:plink_set` | [EXPERIMENTAL] | format written as documented; not yet read by PLINK / GCTA |
| `export:regenie_setlist` | [EXPERIMENTAL] | format written as documented; not yet read by REGENIE / SAIGE-GENE |
| `export:regenie_anno` | [EXPERIMENTAL] | format written as documented; not yet read by REGENIE / SAIGE-GENE |
| `export:regenie_masks` | [EXPERIMENTAL] | format written as documented; not yet read by REGENIE / SAIGE-GENE |
| `export:manifest` | [TESTED] | counts checked in a planted test |
