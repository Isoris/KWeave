# KWeave interface (for the integration lane WL90)

State: branch `feat/wl142-cram-gate-2026-12-18`, `nkmer` 0.4.4 (`nkmer.__version__`), `aamultik` (no version
string). Written 8 Dec 2026, brought to 0.4.4 on 18 Dec 2026 (the "0.4.x" notes below say in which version a rule came).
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
| **feature** (exports) | `feature_id = <feature_level>:<key>`; key = the native id, except a copy: `<Hap>:<gene id>` (CR-87-1, 0.4.1; panel id in `native_id`), or `<Hap>:<gene id>:<contig>:<start0>` from a `copy_key` column (0.4.2); a copy without a key is exported at level `locus` (`locus:<native id>`), so every `copy:` id parses; the gene id is the panel's annotation id on this assembly, not a key across genomes; whitespace, `;`, `,`, `=` are replaced by `_`, and two native ids that give one feature id are refused. `feature_level` = `word_set`, or the level name of the target table (`copy`, `locus`, `subfamily`, `family`, ...). Examples: `word_set:aerolysin_like\|Gar_words`, `copy:Gar:LOC128520195`, `family:TRIM16_like`. | every export file; VCF `ID`; `feature_crosswalk.tsv` |
| set | `<set_type>:<value>` with set_type in `gene`, `domain`, `cluster`, `hog`, `gene_family`, `inversion`, `satellite_array`; or a parent `feature_id`. | set files |
| control | C01-C19 (`nkmer control-matrix`). | gate tables |
| protein / pair (`aamultik`) | sequence ids = FASTA record ids; `pair_id` = given, else `<seq_a>__<seq_b>`; `query_id`, `candidate_id`, `family`. | `pair_*.tsv`, `candidate_rankings.tsv` |

Proposal for the shared WL90 scheme: keep `<level>:<native id>` as the feature id of every tool, with the native id
unchanged, and give links in the annotation columns `parent_feature_id`, `gene`, `domain`, `cluster`, `hog`, `gene_family`,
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
| target table | TSV (`target_definitions/TARGET_TABLE_TEMPLATE.tsv`) | `target_id`, `target_type` (`repeat_unit`, `gene`, `sd_block`, `junction`, `control`, `negative`, `context`, ...: open list, the value is carried, see `MANUAL.md` section 13), `target_class` (`SINGLE_COPY` = control, `NEGATIVE` = NEG- words), then `contig`, `start0`, `end` or `seq_id`; optional `strand`, `haplotype`, `estimator`, `k_role`, `hypothetical`, `context_of`, `no_copy_matching`, `note` (free text, carried into `targets.tsv`, never read as a level); the **levels are exactly the columns named `level:<name>`** (coarse to fine, in column order; an empty cell = the target has no group at that level). Any other column is ignored (`targets.TargetSet.from_tsv`): a level column without the `level:` prefix is not a level |
| reference | FASTA + `.fai` | contig names as in the read alignments |
| read sets | FASTQ / FASTA (`.gz`) (`--reads`), BAM (own reader, `--bam`), CRAM decoded by a native `samtools view` (`--cram` + `--cram-reference`, `CramSource(launcher="native")`, full decode only, [EXPERIMENTAL] `step:count_cram_native`); CRAM / BAM through `samtools` under WSL (`CramSource(allow_wsl=True)`, Python only) | `ReadPolicy`: minimum base quality, drop flags (default 0x900), duplicates kept, pair policy |
| stored counts | `.npy` arrays aligned to the word union + count cache manifests | reused; a word is counted once per source and policy |
| frozen panel words | DataFrame / TSV: `kmer_int` or `kmer`, `word_class`, `multiplicity`, optional `pos0`, `gc_count` | `panel.panel_dosage`, `result_state.target_metrics` |
| control sets | `{name: (gc_count array, count array)}` | single-copy control words of the same fish |
| metrics table (`nkmer states --metrics`) | TSV of `result_state.target_metrics` / `metrics_from_catalogue` rows | section 5.2 |
| depth table (optional) | TSV: `sample`, `target`, `depth_estimate` | same unit as the dosage |
| junction table (optional) | TSV: `sample`, `target`, `junction_n_words`, `junction_share_words_seen`, `junction_dosage` | |
| pedigree / fish table (optional) | the BroodLink `exports/covariates.tsv`, read by name: `fish_id`, `family`, `cc`, `population` (0.4.0 input names still accepted: `sample`, `fish ID`, `fish`, `sample_id`; `broodstock_family`, `family_id`; `network_component`, `CC`, `component`, `pedigree_component`; `broodstock_population`, `pop`); optional `father_id`, `mother_id`, `sex`. A fish listed twice with different attributes is refused | looked up, never inferred; path + md5 in the export provenance |
| feature annotation (optional) | TSV: `feature_id` or `feature_level` + `native_id`; `contig`, `start0`, `end`; optional `strand`, `haplotype`, `gene_id` (with `haplotype`: copy key), `parent_feature_id`, `gene`, `domain`, `cluster`, `hog`, `gene_family` (0.4.0 name `family` accepted), `inversion`, `satellite_array` | default: built from the target table |
| control gate (optional) | TSV / DataFrame of `gate.gate_table` rows: `target`, `call_gate` (+ `sample`, `control_id`, `gate_state`, `allowed_not_tested_reason`) | read by the export (rule 6 of section 6) |
| follow-up inputs | command `followup` (0.4.4): `--states` (state rows), `--target-intervals` (`target`, `contig`, `start0`, `end`), `--reference`, reads per fish (`--bam` / `--cram` / `--reads`), optional `--control-depth` (`sample`, `control_depth`); Python: `followup_plan(targets, reference, count_in_reference)` before the counting pass, then `tile_counts`, `records`, `control_depth` per fish | the report never opens a read set by itself |
| stored gate inputs (command `gate`, 0.4.4) | stored ledger (`control_id`, `status`, `where`, `summary`, `reason`, `result`, `n_cells`, `cells`; optional `sample`, `target`, `policy`), MAPQ rows (C11), k-mer and depth rows (C12), `region_parity` rows (C13), control-word counts `control_set`, `gc_count`, `count` [, `group`] (C14), a stored catalogue folder (C15-C17), a filter record (C18) | MANUAL section 7 |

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

Added in WL142 MS25 (branch `feat/wl142-ports-2026-12-18`): `sample_copy_estimates.tsv` gains `normalisation`
(`GC-matched single-copy control depth (ratio of sums)` or `not GC-matched (--no-gc-match) [EXPERIMENTAL]`),
`default_controls_not_run` (comma list of control ids) and `controls_maturity`; every `discover` / `dosage` run writes
`CONTROL_PLAN.tsv` (`control_id`, `state` RUN / NOT_RUN / NOT_APPLICABLE, `reason`, `applies_to`,
`n_targets_concerned`; header lines name every control that did not run) and, when NEG- absent words were added,
`default_controls/targets_with_default_controls.tsv` + `.fa`.

### 5.1b `nkmer_cli.py measure` (kweave_measure) [EXPERIMENTAL]

Every table has a `#` provenance header (command, inputs with md5, parameters, maturity, sampling statement,
confounders) and a run record `RUN_RECORD_<command>.json`. Estimates are copy equivalents relative to the reference.

| file | key columns |
|---|---|
| `UNIT_ESTIMATES.tsv` (`estimate`) | `locus`, `unit`, `sample`, `n_regions`, `dosage`, `lo`, `hi`, `state` (presence / low / absent / ambiguous / insufficient coverage / not resolvable), `state_reading`, `region_pattern`, `n_regions_below_cut`, `n_regions_ge_presence_point`, `expected_obs_at_half`, `control_depth`, `raw_value`, `normalisation`, `cell_seed` |
| `LOCUS_TABLE.tsv` | `target`, `n_individuals`, `n_not_assessed`, `n_families`, `min`, `median`, `max`, `among_individual_sd`, `among_family_sd_of_medians`, `control_kind`, `control_sd`, `control_sd_note`, `spread_over_control_sd`, `orthogonal_check`, `dependency_class`, `control_depth_min`, `control_depth_max`, `unit`, `copy_number_status` |
| `EVENTS_BY_FAMILY.tsv` | `target`, `state`, `n_individuals`, `n_events_families`, `families`, `event_rule` |
| `EVIDENCE_DEPENDENCY.tsv` | `target`, `estimators`, `dependency_class`, `estimators_sharing_reads`, `independent_estimators` |
| `CONFOUNDERS_PER_INDIVIDUAL.tsv` / `CONFOUNDER_ASSOCIATION.tsv` | `sample`, `control_depth`, `gc_bias_slope`, declared columns / `target`, `confounder`, `kind`, `n`, `association`, `measure` |
| `ESTIMATES_RAW_AND_ADJUSTED.tsv` | input columns + `estimate_raw`, `estimate_adjusted`, `adjusted_for`, `stratum`, `stratum_median` |
| `DEPTH_COMMENTS.tsv` | `sample`, `target`, `normalisation`, `raw_value`, `normalised_value`, `control_depth`, `cohort_control_depth_min/max`, `testability` (TESTABLE / NOT_TESTABLE / VALUE_ABOVE_CUT_AT_LOW_CONTROL_DEPTH), `testability_reason`, `expected_rel_se_at_this_depth`, `precision_basis`, `inside_control_spread_of_1`, `expected_rel_se_at_cohort_min_depth`, `holds_at_cohort_min_depth`, `min_depth_method`, `depth_comment` |
| `CONTROLS_INVENTORY.tsv` / `CONTROL_PLAN.tsv` | `control_id` (C01-C27; C20-C27 proposed), `name`, `tests`, `pass_rule_as_written`, `source`, `nkmer_0_4_4`, `applies_to`, `default` |
| `RELATIONSHIPS_*.tsv` | `number_state` (ESTIMATED unless every C11-C19 gate control passed, then COMPUTED) + the table's own columns |
| `DEPTH_DOSAGE_per_individual.tsv` | `sample`, `setting`, `background_depth`, `n_background_intervals`, `cluster`, `n_assembled`, `n_measured`, `dosage_gene_sum`, `dosage_interval`, `note` |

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

`gate.gate_table` rows per control: `sample`, `target`, the seven columns of `control-matrix` (`control_id`, `control`,
`required_by`, `function`, `fixture_test`, `in_every_production_call`, `pass_rule`), `status` (`RUN`, `NOT_TESTED`,
`MISSING`), `result` (`PASS`, `FAIL`, `REPORTED`, `NOT_TESTED`, `MISSING`), `reason`, `where`, `summary`, `n_cells`,
`cells`, `assembly_version` (`NOT_BOUND` without a reference binding), `allowed_not_tested_reason`, `gate_state`
(`PASS`, `PASS_REPORTED`, `FAIL_RULE`, `FAIL_MISSING`, `FAIL_NOT_TESTED`, `ALLOWED_NOT_TESTED`), `call_gate` (`PASS` /
`FAIL`). The command `gate` (0.4.4) writes `gate_C01_C19.tsv` with these columns plus `run_state` (`RUN` / `NOT_RUN`),
`control_source`, `computed_by_this_command`, and when given `policy`, `panel_reference_sha256`, `run_id`,
`count_store_md5`, `panel_md5`, `panel_version`. A result state and a gate state answer different questions (SPEC
section 4).

### 5.4 `aamultik`

`pair_profiles.tsv` (one row per pair and k), `pair_summary.tsv`, `legacy_j4.tsv`, `reference_pairs.tsv`,
`reference_vectors.tsv`, `reference_profiles.tsv`, `family_splits.tsv`, `candidate_rankings.tsv` (`method`, `query_id`,
`candidate_id`, `rank`, `score`, `margin_to_next`, `ambiguity`, ...), `changed_matches.tsv`,
`benchmark_comparison.tsv`, `sixframe_candidates.tsv`, `run_manifest_<command>.json` (`input_kind` = `fixture` or `user`).

## 6. EXPORTS (GWAS / QTL / breeding)

Written by `nkmer dosage` (folder `export/`), `nkmer states`, `nkmer export`, or `nkmer.export.export_all(...)`.
One row = one fish x one feature, at every level the run measured. Group-level features (family, cluster, locus) are the
engine's own group-level estimates; the export does not sum copy rows into groups.

Since nkmer 0.4.1 (branch `fix/verify-2026-12-12`, fix round of the verify pass of 12 Dec 2026) every TSV export starts
with three lines: `#weave-provenance: {json}` (tool, tool_version, assembly, assembly_version + its source, frame,
coordinates, created, command, parameters, selection + rule, gate rule, inputs with path / bytes / md5; the same form as
the WeaveSuite contract, read by `contract.read_tsv(with_meta=True)`), `# coordinates: 0-based half-open` and
`# maturity: <label> <reason>`; then `#` comment lines (gate summary, selection, fish-attribute source; 0.4.2: `# gate:`
line of the group files, `gene_family membership_basis=...` of the annotation and set files, the copy-key note), then
the header. 0.4.2 adds the reference used to `inputs` (`role` `reference`, `sha256` read from a SHA256SUMS file beside
it, `sha256_source` says "not recomputed"), `gate_binding` and `membership_basis`.
Read them with `pandas.read_csv(..., comment="#")`. The PLINK `.fam` / `.set` and REGENIE files have no comment lines
(their formats have none): their labels and provenance are in `EXPORT_MANIFEST.json`.

| File | Content |
|---|---|
| `dosage_long.tsv` | the complete table; columns below |
| `dosage_matrix.tsv` | features x fish, value or `NA` |
| `state_matrix.tsv` | features x fish, the contract state |
| `dosage.vcf` | VCF 4.3, one record per feature with coordinates on one contig; **not written** when no feature has coordinates (the manifest says so in `files_not_written`) |
| `vcf_not_exported.tsv` | features without a single interval, with the reason (they are in the long table) |
| `feature_annotation.tsv` | `feature_id`, `feature_level`, `native_id`, `contig`, `start0`, `end`, `strand`, `haplotype`, `n_contigs`, `parent_feature_id`, `gene`, `domain`, `cluster`, `hog`, `gene_family`, `inversion`, `satellite_array`, `unit`, `n_units_reference`, `n_words`, `k`, `estimator`, `value_type`, `panel_version`, `assembly_version`, `source_tool` (+ `gene_id` when the target table has it) |
| `feature_crosswalk.tsv` (new) | `feature_id`, `tool`, `native_id`, `native_table`, `note` (contract crosswalk columns): the panel copy id of every copy feature, and the native id of every other feature |
| `covariates.tsv` | per fish: `fish_id`, `family`, `cc`, `population`, `group_reason` (0.4.2), `broodstock_family`, `network_component` (alias copies, see below), `n_features`, `n_features_with_value`, `control_depth`, `n_<tool state>` per state, `n_controls`, `sample_checks_caller`, `sample_checks_caller_pass`. A fish without a group: `unassigned` (contract no-group word) and the reason in `group_reason` |
| `samples.fam` | PLINK `.fam`: family (the fish id when the fish has no family), fish, father, mother (0 unless given), sex, phenotype -9 |
| `group_summary.tsv` | per feature x group, `group_type` in `all`, `family`, `cc`, `population`: `n_fish`, `n_used`, `n_withheld_by_gate` (0.4.2), `n_with_value`, `n_not_found_class` (contract NOT_FOUND), `n_tested`, shares, dosage mean / median / min / max / sd over the used rows, `n_<tool state>`; fish without a group are in `all` only |
| `fixed_differences.tsv` | per feature x ordered pair of groups (`group_type` `family` / `cc` / `population`): `found_in_a_not_found_in_b` (every tested fish of A has a value, every tested fish of B is NOT_FOUND, >= `min_fish` tested fish each, default 3); with `--dosage-ranges` also `dosage_ranges_disjoint_a_above_b` |
| `feature_sets.tsv`, `sets_plink.set`, `sets_regenie.setlist.tsv`, `sets_regenie.anno.tsv`, `sets_regenie.masks.tsv` | feature -> set (`gene`, `domain`, `cluster`, `hog`, `gene_family`, `inversion`, `satellite_array`, `parent`) for aggregation tests; ids are the VCF ids |
| `EXPORT_MANIFEST.json` | provenance; counts of rows, values, missing rows, VCF records; contract states and tool states; `call_gate` summary (rule, rows per gate state, values withheld, `rows_fail_member`, allow-listed NOT_TESTED controls such as C13 with their targets, `binding`, `gate_fish_not_in_export`, `export_fish_without_gate_row`, `gate_rows_matching_no_feature` with their counts); `n_cells_not_assessed_by_selection`; `fish_not_in_pedigree`; `near_identical_fish_ids`; `reference`; `membership_basis`; state maps; maturity and reason per file; `files_not_written`; column aliases |

`dosage_long.tsv` columns (0.4.1, unchanged in 0.4.2): `fish_id`, `feature_id`, `feature_level`, `native_id`, `value`, `value_type`
(`kmer_dosage_estimate`), `unit`, `estimator` (`<estimator>|policy=<p>|control_set=<c>`, the parts that are given),
`state` (**contract state**: `VALUE`, `NOT_FOUND`, `LOW_SIGNAL`, `NOT_TESTABLE`, `NOT_ASSESSED`, `NOT_CALLED`),
`missing_reason`, `tool_state` (the KWeave word: result state or estimate status; 0.4.2 also
`NO_ROW_FOR_SELECTED_COMBINATION`), `quality` (`PASS`, `MISSING`, or a `;`-list of `FLAGGED`, `GATE_FAIL`,
`GATE_FAIL_MEMBER`, `GATE_NOT_RUN`, `PASS_UNBOUND` (0.4.3: a PASS of a gate table without binding columns)), `call_gate` (`PASS`, `PASS_ALLOWED_NOT_TESTED`, `FAIL`, `FAIL_MEMBER` (0.4.2),
`NOT_RUN`), `upper_bound_95`, `estimate_before_state`, `n_copies_covered`, `n_copies_reference`, `note`, `flags`,
`control_depth`, `policy`, `control_set`, `source_tool`.

VCF: `REF` = `N`, `ALT` = `<KDOS>`, `ID` = `feature_id`; INFO `END`, `LEVEL`, `UNIT`, `NUNITS`, `NS`, `PARENT` and the
link columns in upper case; FORMAT `GT:VAL:UB:ST:EST:FT`: `GT` = `./.` (no genotype is called from a dosage), `VAL` =
dosage estimate, `UB` = one-sided 95 % upper bound (not-found rows), `ST` = KWeave state, `EST` = estimator with policy
and control set, `FT` = `PASS`, the contract missing state, or the `;`-joined filter words of a flagged value
(`FLAGGED`, `LOW_REL_COHORT`, `GATE_FAIL`, `GATE_FAIL_MEMBER`, `GATE_NOT_RUN`, `PASS_UNBOUND`; every FT word has a
`##FILTER` line since 0.4.2). The `VAL` FORMAT line says "not a copy number". **No `DS`** (CR-ALL-6 / CR-87-10: `DS` is
for hard calls 0 / 1 / 2 only). Header lines `##kweave_provenance=`, `##kweave_call_gate=` (and `##kweave_gate=UNBOUND ...`
for an unbound gate), `##kweave_maturity=`. An INFO line of a link column (`GENE_FAMILY`, `CLUSTER`, ...) is written only
when a feature in the VCF carries a value of it (0.4.3); the `GENE_FAMILY` INFO description carries `membership_basis=`. Sample columns = fish IDs. ALT is `<KDOS>` (the WeaveSuite SPEC names
`<FEATURE>`: an open decision of the method owner, listed in SPEC section 10 with what a reader can do meanwhile; the
code writes `<KDOS>` until it is decided).

Rules of the export:

1. A value is a k-mer dosage estimate in assembled-unit equivalents. It is not a copy number and not a diploid
   alternate-allele dosage (it is not bounded by 2).
2. Only contract state `VALUE` carries a value. Every other state is **missing with the reason**: `value` = `NA` (VCF
   `.`), `missing_reason` filled, never 0. The engine's number stays in `estimate_before_state`. `export.check_long`
   refuses a table that breaks this.
3. State maps (explicit; a word that is not listed stops the export): result states `DOSAGE_ESTIMATED`,
   `LOW_RELATIVE_TO_COHORT` -> `VALUE`; `NOT_FOUND`, `NOT_FOUND_JUNCTION_SUPPORTED` -> `NOT_FOUND`; `LOW_SIGNAL`;
   `NOT_TESTABLE`. Estimate statuses of `sample_copy_estimates.tsv`: `ESTIMATED`, `DETECTED` -> `VALUE`;
   `NOT_DETECTED` -> `NOT_FOUND`; `ESTIMATED_SUBSET_OF_COPIES`, `UNRESOLVED`, `NO_CORE_MARKER`, `NO_MULTICOPY_MARKER`,
   `NO_ELIGIBLE_MARKER`, `EXCLUDED_FROM_COPY_MATCHING` -> `NOT_TESTABLE`; `NOT_COUNTED` -> `NOT_ASSESSED`.
   `LOW_RELATIVE_TO_COHORT` is a measured value: state `VALUE`, quality `FLAGGED`, VCF FT `LOW_REL_COHORT` (0.4.2).
4. A group row that covers fewer copies than the group has (`ESTIMATED_SUBSET_OF_COPIES`; any value or not-found row
   whose `n_copies_covered` < `n_members_reference`, whatever the estimator (0.4.2); a `copy_sum` row without
   the coverage columns) is `NOT_TESTABLE` with the covered share in `missing_reason` (e.g. `partial copy sum: 1 of 10
   copies covered (share 0.10)`); the number is in `estimate_before_state`, the note in `note`. Covered > reference
   stops the export; so do (0.4.3) `n_members_reference` 0 (any estimator), a negative count, and a coverage cell that
   holds text (an empty string or a non-number; the message names the column and the row). A cell that is NA (as the
   engine writes it) means "not given"; a `copy_sum` row with NA coverage names the column that is NA.
5. One row per fish x feature. Two policies, estimators or control sets for one cell are refused unless the caller names
   the combination (`selection=dict(policy=..., estimator=..., control_set=...)`, CLI `--policy`, `--estimator`,
   `--control-set`) or the input marks exactly one combination per cell `export_default = yes`. The rule used is in the
   provenance (`selection_rule`) and the combination in `estimator`. **A cell without a row of the chosen combination is
   never dropped** (0.4.2): it is a `NOT_ASSESSED` row (`tool_state` `NO_ROW_FOR_SELECTED_COMBINATION`), counted in the
   long-table header and the manifest. A fish x feature in both the state rows and the estimate rows with the same
   feature id AND native id: the state row is exported (counted in the manifest); feature-id collisions are checked over
   both parts first.
6. Control gate (`gate=` / `--gate`, rows of `gate.gate_table`): `call_gate` per row. `gate_state` (PASS, PASS_REPORTED,
   ALLOWED_NOT_TESTED, FAIL_MISSING, FAIL_NOT_TESTED, FAIL_RULE) and `call_gate` (PASS, FAIL) are checked against these
   vocabularies; an unknown word or a disagreement stops the export. Binding (0.4.2): the gate's `assembly_version`,
   `panel_reference_sha256`, `panel_version`, `panel_md5`, `run_id`, `count_store_md5` columns, where present, must equal
   the export's values (`assembly_version`, the reference sha256, `panel_version`, `binding=` / `--run-id`,
   `--count-store-md5`, `--panel-md5`), else the export stops. A fish row and an all-fish row for one cell: the LOWEST
   holds, unless the fish row says `precedence` = `fish_specific_over_all`. Gate fish not in the export, export fish
   without a gate row and gate rows matching no feature are counted in the header and listed in the manifest.
   A gate table without any binding column (0.4.3) is UNBOUND: the CLI refuses it (`--require-bound-gate`, default ON;
   `--no-require-bound-gate` to apply it); `export_all(require_bound_gate=False)` (library default) applies it with header
   line `# gate: UNBOUND {no assembly_version / panel / run columns}`, quality `PASS_UNBOUND` instead of `PASS`, and the
   maturity key `step:gate_unbound` ([EXPERIMENTAL]) on every gated file; manifest `gate_unbound`.
   A member's FAIL reaches every parent feature of that fish (`parent_feature_id`, or the family of a panel copy id):
   `call_gate` = `FAIL_MEMBER`. Rule `withhold_failed` (default): a value of a FAIL / FAIL_MEMBER gate becomes
   `NOT_TESTABLE` with the reason (`call gate FAIL: <controls>`, `member gate FAIL: n of m members (...)`); a value
   without a gate run keeps its value with quality `GATE_NOT_RUN`. `flag`: every value kept, quality `GATE_FAIL` /
   `GATE_FAIL_MEMBER` / `GATE_NOT_RUN`. `withhold_not_pass`: only PASS values kept. Allow-listed NOT_TESTED controls
   (C13, C19) are printed in the header, the VCF and the manifest (`PASS_ALLOWED_NOT_TESTED`).
7. Ids: `<level>:<key>`; a copy is `copy:<Hap>:<gene id>` (the HOGweave copy key): from a `copy_key` column (0.4.2), else
   `gene_id` + `haplotype` columns, else the panel copy id `<family>|<Hap>|<gene id>|<anchor>` (anchor not read); the
   panel id is in `native_id` and `feature_crosswalk.tsv`. **Two copies of one gene on one haplotype** give one key and are
   refused; the way out is a `copy_key` column in the target table / annotation with `<Hap>:<gene id>:<contig>:<start0>`
   for the extra copies (renaming the panel id does not change the key); the `:<contig>:<start0>` suffix must equal the
   copy's own contig and start0 in the annotation and lie within the contig lengths when given, else refused (0.4.3).
   A copy without any `<Hap>:<gene id>` is exported
   at level `locus` (`locus:<native id>`), so every `copy:` id parses as `<Hap>:<gene>` under the contract. The `<gene
   id>` of a copy key is the panel's annotation id (LiftOn LOC id) of THIS assembly (the provenance's
   `assembly_version`), not a key across genomes or annotations (header of the annotation and the crosswalk). Two
   native ids that give one feature id (after cleaning or keying) are refused with both named. No code reads a
   coordinate out of an id.
8. Family, cc and population are read by name from the BroodLink covariates table (`fish_id`, `family`, `cc`,
   `population`; 0.4.0 names accepted on input). Two accepted names of one attribute in one table must hold the same
   values, else the table is refused naming both (0.4.2); with `fish_id` AND `sample` that differ, the fish column must be
   declared (`pedigree_fish_column=`, `--pedigree-fish-column`). Fish ids must be printable ASCII without white space
   and without `;` `,` `=` (0.4.3; refused naming the id and the character; never stripped or rewritten), and two fish
   ids that would give one VCF / .fam id are refused. A fish (or column) that is not there gets `unassigned` (contract no-group word) with the reason in
   `group_reason` and is in no group row; fish not in the pedigree are counted and listed in the manifest. Near-identical
   fish ids (case, zero padding: CGA69 / CGA069) raise a warning and are listed in the manifest and (0.4.3) in a header
   line of the long table, the matrix, covariates and the group files; the ids are unchanged.
   A fish listed twice with different attributes is refused. Source path + md5 in the provenance and the covariates
   header.
9. Maturity: each file takes the lowest label of what it holds: the policies of its rows (`MAPQ20_or_more` ->
   `[EXPERIMENTAL]`, a policy that is not in `maturity.POLICY_MATURITY` -> `[EXPERIMENTAL]`, no policy stated ->
   `[EXPERIMENTAL]`), the input steps (the `dosage` command adds the generic catalogue path, `[EXPERIMENTAL]`),
   BroodLink family / CC (`covariates.tsv`, `samples.fam`, `group_summary.tsv`, `fixed_differences.tsv` ->
   `[METHOD NOT YET CORRECT]` when a pedigree with family or CC is given; a run-time warning is raised), panel-label
   `gene_family` (`feature_annotation.tsv`, the set files and the VCF -> `[METHOD NOT YET CORRECT]`, header
   `membership_basis=panel label (not sequence-derived)`, unless a registered membership table is given), and no gate
   (`group_summary.tsv`, `fixed_differences.tsv` -> `[EXPERIMENTAL]`).
10. `group_summary` and `fixed_differences` are counts over the fish of the table (sample level), with n in every row,
    over the rows that pass the gate rule only (`n_used`, `n_withheld_by_gate`, `# gate:` header line).

**Column aliases (one version).** 0.4.0 -> 0.4.1: `covariates.tsv` `broodstock_family` -> `family`,
`network_component` -> `cc` (the old columns stay as copies in 0.4.1 and are removed in the next version);
`group_summary.tsv` / `fixed_differences.tsv` `group_type` values `broodstock_family` / `network_component` -> `family` /
`cc` (no alias: a value, not a column); `feature_annotation.tsv` and the set files `family` (gene family) ->
`gene_family` (no alias column, because the bare `family` now means the sib family; an input annotation with `family` is
read as `gene_family`). `gene_family` holds the panel family label (e.g. `aerolysin_like`) until the panel carries the
catalogue family id (`GFC139`, CR-87-2, next panel build). `state` changed meaning: 0.4.0 tool word -> 0.4.1 contract
state; the tool word is in `tool_state`.

What KWeave does not write: PLINK `.bed` / `.bim` (a dosage estimate is not a biallelic genotype; `.fam` and the set
files are written), variant calls, domain coordinates (it passes a `domain` column through when the annotation has one).

**What exists and what does not (CR-87-4, CR-87-7, CR-87-8; statement, not code):**
- CR-87-4 ArchWeave targets: the ArchWeave target table has the `nkmer` target schema (`TargetSet.from_tsv`), so
  `nkmer_cli.py discover --targets <ArchWeave targets.tsv>` builds its catalogue and `nkmer_cli.py dosage --targets
  <...> --reads|--bam ...` counts it. No ArchWeave target table has been counted yet (no run in this round: no read set,
  CRAM or count store was opened).
- CR-87-7 parent estimators: group estimators exist for groups of copies that are columns of the target table
  (`direct_q`, `assembly_ratio`, `copy_sum`; a subset is NOT_TESTABLE, rule 4). **No estimator is defined for an
  ArchWeave unit array (from its units and junctions) or for a SatChain array.** Such cells are `NOT_ASSESSED` until one
  is defined (next version); KWeave does not aggregate unit rows into an array value, and the export never does.
- CR-87-8 per-copy word states: not emitted by `nkmer` in 0.4.1. `report_table:per_copy` passes the caller's rows
  through ([EXPERIMENTAL]); the lane WL73 tables stay the only source (next version).
- Family membership (MRB063): `nkmer.membership.load_family_membership(path, registry=...)` is the only package entry
  for copy -> gene-family membership. The table must be a row of a registry TSV (`path`, `md5`, `copy_column`,
  `family_column`, `id_space`, `membership_basis`, `method_reference` (0.4.3: path AND md5 of the table or run that
  produced the membership, required for every accepted basis; since K-N16 the named file must exist and its md5 must
  equal the stated md5)); the md5 is read from the registry and compared with the
  file; a `membership_basis` that is a label / description / name match or not stated is refused, whatever the values
  look like; description-like key columns and values with white space are refused. Family values that read like a name
  cannot be refused by form alone: they are counted (`n_label_form_values`) and reported. `export_all(family_membership=...)`
  takes `gene_family` of copy features from it after reading the registry row and the file md5 again (0.4.3: a frame is
  not trusted on its attrs; a frame that differs from the registered file is refused); copies matched / not matched go to
  the header and the manifest (`family_membership`); 0 matched is refused; a share below `membership_min_share` (default
  1.0) keeps the gene_family files [METHOD NOT YET CORRECT] (`step:gene_family_membership_partial`) with the reason.
  `membership_basis` is never empty (`no gene_family values` when there are none). The cohort pilots `fc07c_cohort_gfc.py`, `fc07c_cohort_report.py`,
  `wl70_gate_c11_c19.py`, `fc07e_mapq_bins.py` (bed step) and `fc07f_panel_extension.py` (`gene_body_intervals`) still
  group by label (method under review; they warn at run time).

## 7. Working with the other tools

| Partner | Join |
|---|---|
| HOGweave | `target_id` = copy id; HOG / OG / gene-family ids as level columns of the target table, or as `hog` / `gene_family` / `cluster` columns of the feature annotation (an input column `family` is read as `gene_family`; the bare `family` of the fish side is the sib family). Copy key `copy:<Hap>:<gene id>` = the HOGweave key only when both use the same annotation of the same assembly (not checked by KWeave). HOGweave imports `aamultik` from `lanes/L07_multik_protein_matcher/code` (sibling folder name kept). |
| BroodLink / pedigree | the fish table (section 4.1): fish ID, family, component (CC), population, optional parents |
| ArchWeave / SD pipeline / SatChain | `cluster`, `inversion`, `satellite_array` columns of the feature annotation; intervals 0-based half-open |
| WeaveSuite wrapper | CLI: `python nkmer_cli.py <command>`, `python multik.py <command>`; Python: `import nkmer`; every command resolves its own paths and prints them |

## 8. Versions and compatibility

`nkmer.__version__` = 0.4.4 (branch `feat/wl142-cram-gate-2026-12-18`: commands `gate`, `followup`, `dosage --cram`,
`export --family-membership`; no rule changed; 0.4.3 = closing patch on `fix/verify-2026-12-12`, kept by the crosshap
branches of 17 Dec; 0.4.2 = fix round 2; 0.4.1 = round 1 on the same branch; 0.4.0 on `review-2026-12-08`). `ENGINE_VERSION` (written into count caches and panel manifests) stays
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
| `export:vcf` | [EXPERIMENTAL] | content checked field by field in a planted test; the file has not been read by an independent parser (bcftools, PLINK); the dosage is in FORMAT VAL (GT ./.), not in DS, and <KDOS> is not a standard allele |
| `export:crosswalk` | [TESTED] | feature id -> native id of every feature; collisions refused (planted tests, tests/test_export_fix_2026_12_12.py) |
| `export:vcf_not_exported` | [TESTED] | planted feature without coordinates is listed with the reason |
| `export:feature_sets` | [TESTED] | long set table from the annotation links; planted test |
| `export:plink_set` | [EXPERIMENTAL] | format written as documented; not yet read by PLINK / GCTA |
| `export:regenie_setlist` | [EXPERIMENTAL] | format written as documented; not yet read by REGENIE / SAIGE-GENE |
| `export:regenie_anno` | [EXPERIMENTAL] | format written as documented; not yet read by REGENIE / SAIGE-GENE |
| `export:regenie_masks` | [EXPERIMENTAL] | format written as documented; not yet read by REGENIE / SAIGE-GENE |
| `export:manifest` | [TESTED] | counts checked in a planted test |

## 10. Cross-haplotype shared words (`nkmer crosshap`, 17 Dec 2026) [EXPERIMENTAL]

Inputs (folder; `pilot/crosshap_inputs_2026-12-17.py` writes it): `copies.tsv` (`copy_id`, `haplotype`, `native_id`,
`contig`, `start0`, `end` 0-based half-open, `strand`, `has_gene_model`, `role`, `clusters`, `source`), `cds_segments.tsv`
(`copy_id`, `contig`, `start0`, `end`, `transcript_id`, `source`), `clusters.tsv` (`cluster_id`, `haplotype`, `copy_id`,
`cluster_set`), `catalogue_pairs.tsv` (`cluster_a` Gar, `cluster_b` Mac, `cluster_set`), `cluster_labels.tsv`,
`anchor_pairs.tsv` (`pair_id`, `run`, `scope` flank / inside, `copy_gar`, `copy_mac`), `INPUTS_md5.tsv`.

Outputs per k and basis family (`cds`, `gene_span`), every file with `#weave-provenance`, coordinates, maturity, units
and background header lines: `CROSSHAP_copies_<basis>_k<k>.tsv.gz` (one row per copy, state and reason),
`CROSSHAP_copy_pairs_<basis>_k<k>.tsv.gz` (Gar x Mac pairs with >= 1 shared word: `n_words_*`, `n_shared`, `jaccard`,
`containment_gar_in_mac`, `containment_mac_in_gar`, `n_shared_specific_bg_genome`, `n_shared_family_panel`,
`n_shared_other_bg_genome`, `n_shared_in_repeat`, `occ_shared_*` / `occ_share_*` (multiplicity), best / reciprocal flags,
`equal_native_id`, `in_catalogue_array_pair`, `coverage_*_by_shared`, `coverage_state`), `CROSSHAP_arrays_*`,
`CROSSHAP_array_pairs_*` (all array pairs with >= 1 shared word plus every catalogue pair; union of words with each copy
once; counterpart counts and shares both ways; best / reciprocal best arrays; `catalogue_pair` tag;
`equal_catalogue_label` flag), `CROSSHAP_controls_*.tsv` and `CROSSHAP_controls_all.tsv` (POS+, NEG-1, NEG-2, ID_FLAG with
n and denominator), `CROSSHAP_k_sensitivity_array_pairs.tsv.gz` (k side by side), `CASE_<TRIM|CTL|GFC139>_*`,
`heldout_NLR/`, `DONE_<basis>_k<k>.json`, `NEG2_<basis>.json`, `CROSSHAP_run_summary.json`.

Added by the check of r1 (existing columns keep name, place and meaning; new ones follow them):
- copy pairs: `jaccard_nonrepeat`, `mac_is_best_of_gar_*`, `gar_is_best_of_mac_*`, `reciprocal_best_*`, `best_tie_*`, `state_*`
  with `*` = `nonrepeat` and `specific`; array pairs the same with `mac_is_best_array_of_gar_*`, `gar_is_best_array_of_mac_*`,
  `reciprocal_best_array_*`, plus `state_reason`. Flags are `yes` / `no`, or NA when one unit has no such word (see `state_*`).
- copies and arrays: `n_words_nonrepeat`, `best_partner_nonrepeat` (arrays: `best_array_nonrepeat`), `best_jaccard_nonrepeat`,
  `n_best_ties_*`, `best_is_reciprocal_*`, `state_*`, `state_reason_*`.
- array-level rows: `array_membership_basis`. `NOT_TESTABLE` array pairs have NA measures. The k-sensitivity table has
  `state_k<k>` and `state_reason_k<k>`.
- `NEG2_<basis>.json` is now an object with `code` and `rows`.
