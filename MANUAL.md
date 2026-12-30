# KWeave manual

For `nkmer` 0.4.4 (`nkmer.__version__`), `aamultik` 0.1.0 and `otosynteny`, on the branch
`feat/wl142-cram-gate-2026-12-18` (18 Dec 2026). Rules: `SPEC.md`. Files and columns: `INTERFACE.md`. Changes: `CHANGES.md`.
Open decisions: `SPEC.md` section 10 (section 15 below lists them).

## 1. Requirements

Python 3.11 with numpy, pandas, scipy (result states), pytest (tests); matplotlib only for pilot figures and `oto.py
figure`. There is no requirements file and nothing is installed: run the scripts from their folder. No external k-mer
counter. FASTQ / FASTA and BAM need nothing else (pure-Python readers). CRAM needs `samtools` (section 3.2).

```text
lanes/L09_nucleotide_kmer_engine/code/     nkmer_cli.py   + package nkmer/
lanes/L07_multik_protein_matcher/code/     multik.py, oto.py + packages aamultik/, otosynteny/
```

On a new machine, create the two paths files from their templates first (section 14). Memory: the engine holds the
word union and one count array per policy in memory. Before a run on a 16-GB machine, check that more than 1.2 GB is
free; run one process at a time.

## 2. First run (no data needed)

```text
cd lanes/L09_nucleotide_kmer_engine/code
python -B nkmer_cli.py                self-test (= nkmer_cli.py selftest): discover -> count -> dosage -> PASS / FAIL
python -B nkmer_cli.py settings       every default and where it comes from
python -B nkmer_cli.py control-matrix the 19 controls of a production call
python -B nkmer_cli.py maturity       the label of every step, export and command

cd lanes/L07_multik_protein_matcher/code
python -B multik.py                   self-test on the synthetic fixture (= multik.py selftest)
python -B oto.py                      self-test on the planted fixture (= oto.py selftest)
```

`selftest` takes no option. It builds the synthetic fixture in a temporary folder, counts simulated reads and prints
`SELF-TEST PASSED` or `SELF-TEST FAILED` with the failing check; it reads no project data.

## 3. Marker discovery and dosage from reads

### 3.1 Target table, read sets and options

Write a target table (`target_definitions/TARGET_TABLE_TEMPLATE.tsv`): one row per copy, intervals 0-based
half-open. Fixed columns: `target_id`, `target_type`, `target_class`, `contig`, `start0`, `end`, `strand`, `seq_id`,
`hypothetical`, `k_role`, `estimator`, `note`, `haplotype`, `context_of`, `no_copy_matching`.

- Levels are ONLY the columns named `level:<name>` (for example `level:family`, `level:subfamily`, `level:locus`,
  `level:copy`), coarse to fine. Any other extra column is ignored (it is not a level and not an error).
- `note` is free text, carried into the outputs, never read by the method.
- `target_type`: what the row is (`copy`, `locus`, `junction`, `control`, `negative`, ...; the template lists them).
- `target_class`: the class the words are reported under; control targets have class `SINGLE_COPY`, NEG- targets
  class `NEGATIVE`.
- `seq_id`: a sequence-only target (no interval); its sequence comes from `--targets-fasta`.
- `hypothetical`: `yes` for a sequence that is not in the assembly (for example a planned junction); its words are
  counted but never claimed as a copy of the assembly.
- `k_role`: the role of the words of this target (core / specific / context), as in the template comments.
- `context_of`: the target this row is the flank or context of.
- `no_copy_matching`: `yes` keeps the row out of copy matching (status `EXCLUDED_FROM_COPY_MATCHING`).

```text
python -B nkmer_cli.py discover --targets targets.tsv --reference ref.fa --out out/
python -B nkmer_cli.py dosage   --targets targets.tsv --reference ref.fa --out out/ \
        --reads FISH1=FISH1_R1.fq.gz,FISH1_R2.fq.gz --bam FISH2=FISH2.bam --cram FISH3=FISH3.cram --cram-reference ref.fa \
        --pedigree fish_table.tsv
```

`--reference`, `--exclude-bed`, `--exclude-fasta`, `--cache-dir`, `--k`, `--out` are resolved by the tool (argument,
then environment, then `nkmer_paths.json`); each resolved value is printed. `--targets` and the read sets cannot be
guessed.

All `dosage` options (the catalogue options are shared with `discover`):

| Option | Meaning | Default |
|---|---|---|
| `--targets-fasta F` | FASTA of the sequence-only targets (`seq_id` rows) | none |
| `--extra-reference name=path` | another assembly whose word counts are reported beside the panel; never a filter | none |
| `--exclude-fasta F`, `--exclude-bed B` | words of these repeats / intervals are excluded (repeatable) | paths file |
| `--near-match-reference` | also count the one-substitution neighbours of each word in the reference (off-target check) | off |
| `--haplotype name=prefix` | contig prefix of each haplotype of a combined reference (repeatable) | paths file |
| `--background own\|all\|<names>` | haplotype(s) that must carry a copy of the group for a word to be accepted | `own` |
| `--reads sample=f[,f]` | FASTA / FASTQ (.gz ok), repeatable | |
| `--bam sample=file` | BAM, pure-Python reader, repeatable | |
| `--cram sample=file` | CRAM through a native samtools (section 3.2), repeatable | |
| `--cram-reference F` | FASTA (+ `.fai`) the CRAMs were aligned to | required with `--cram` |
| `--samtools P` | samtools executable | `NKMER_SAMTOOLS`, else `samtools` on PATH |
| `--samtools-threads n` | samtools `-@` | 2 |
| `--min-base-quality q` | bases under q end a word (minQ) | settings (0) |
| `--drop-duplicates` | drop reads flagged 0x400 | duplicates kept |
| `--pair-policy both\|first_only` | count both mates, or the first mate only | `both` |
| `--no-gc-match` | control depth from all control words, not the GC-matched ones | GC-matched |
| `--ploidy-factor x` | the depth denominator is multiplied by x (normalised count / (control depth x ploidy factor)) | 1 |
| `--no-states` | 0.3.0 outputs only: no result states, report or exports | states on |
| `--pedigree`, `--annotation`, `--depth`, `--junction` | fish table, feature annotation, depth rows, junction rows | none |
| `--policy`, `--estimator`, `--control-set`, `--gate`, `--gate-rule`, `--assembly-version`, `--run-id`, `--count-store-md5`, `--panel-md5`, `--pedigree-fish-column`, `--[no-]require-bound-gate` | as for `export` (section 6) | |

Secondary (0x100) and supplementary (0x800) records are always dropped (stream filter `-F 0x900`).

### 3.2 CRAM route (one command)

```text
python -B nkmer_cli.py dosage --targets targets.tsv --reference ref.fa --assembly-version <v> --out out/ \
        --cram FISH1=FISH1.cram --cram FISH2=FISH2.cram \
        --cram-reference <FASTA the CRAMs were aligned to, with its .fai> \
        [--samtools <path to samtools>] [--samtools-threads 2]
```

What it does, per CRAM: `samtools view -H -T <ref> <file>` gives the header; its `@SQ` names and lengths must equal the
`.fai` of `--cram-reference` (else `ReferenceMismatchError`: nothing is decoded against another assembly version);
then `samtools view -@n -F 0x900 -T <ref> <file>` streams every primary record (full decode) into the counter.
`REF_PATH` and `REF_CACHE` are set to a path that does not exist, so samtools never fetches a reference from the
network. A non-zero samtools exit stops the run with its stderr. Every check runs before the catalogue is built:

- no `--cram-reference`, or the FASTA or its `.fai` missing: the command stops and names the file;
- no samtools: the command stops with "samtools ... not found {missing runtime dependency}" and says how to give it.

Label: `[EXPERIMENTAL] step:count_cram_native`. On the development machine samtools is not installed, so the planted
BAM-against-CRAM identity test (`tests/test_wl142_commands.py`) is SKIPPED with that reason; the pipeline itself
(header check, filter, Phred+33 SAM text into the same counter) is tested with a stand-in that serves a BAM as SAM
text: identical counts to the BAM reader. Install samtools (>= 1.10) and rerun that test file to lift the skip.

Region mode (`cram-plan --regions-bed`, records of a BED and the unplaced reads only) keeps its label
`[METHOD NOT YET CORRECT]` as a read source of a dosage: use full decode.

Earlier route (still available as `cram-plan`, section 8): samtools under WSL, CRAM bytes piped from Windows. That
route counted the cohort CRAMs (section 16). The native route uses the same samtools call (`view -F 0x900 -T <ref>`,
full decode, network reference off) without WSL.

### 3.3 What `dosage` writes (columns read from the code)

| Files | Since |
|---|---|
| catalogue tables, `sample_copy_estimates.tsv`, `marker_counts.tsv`, `control_depth.tsv`, `mixture_components.tsv` | 0.3.0, unchanged |
| `RESULT_STATE_*.tsv`, `CC_REPORT_flagged_fish_x_target.tsv`, `FOLLOWUP_trigger_table.tsv`, `FOLLOWUP_not_followed.tsv`, `RESULT_REPORT_parameters.json` | 0.4.0, default |
| `export/` (long TSV, matrices, VCF, annotation, covariates, `.fam`, group summary, fixed differences, set files) | 0.4.0, default |

Columns (run of the fixture, 18 Dec 2026; `level@name` columns repeat for every level of the target table):

| File | Columns |
|---|---|
| `targets.tsv` | the target table as read, with the fixed columns of 3.1 and the `level:` columns |
| `marker_panel.tsv` / `marker_candidates.tsv` | `panel_version` (panel only), `kmer`, `k`, `gc_count`, `max_homopolymer`, `distinct_dimers`, `softmask_frac`, `target_class`, `k_role`, `n_targets`, `target_occurrences`, `n_targets_all_haplotypes`, `anchor_target`, `anchor_pos0`, `ref_count`, `ref_in_target`, `off_target`, `competitor_occ`, `competitor_occ_outside_background`, `competitor_labels`, `leakage_tolerated`, `excluded_by`, `quality_flags`, then per level `group@L`, `specific@L`, ..., then `status`, `reason` |
| `marker_occurrences.tsv` | `kmer`, `target_id`, `pos0` |
| `marker_copy_incidence.tsv` | `kmer`, `target_id`, `haplotype`, `count`, `first_pos0` |
| `exclusion_impact.tsv` | `target_class`, `n_candidate_kmers`, one `removed_by:<source>` per exclusion source, `removed_by:off_target`, `removed_by:competitor`, `removed_by:quality_flag_rejected`, `n_removed_any`, `n_kept` |
| `target_resolution.tsv` | `target_id`, `target_type`, `target_class`, `haplotype`, `in_background`, `no_copy_matching`, `length`, `n_valid_windows`, `n_distinct_kmers`, per level `group@L`, `n_specific_carried@L`, `status@L`, `finest_level_resolved` |
| `resolvability.tsv` | `level`, `group`, `n_members`, `target_types`, `target_classes`, `n_candidate_kmers`, `n_specific`, `n_core`, `n_tracts_specific`, `n_regions_specific`, `n_regions_core`, `max_region_share`, `n_nonoverlap_specific`, `historical_min3`, `n_members_with_specific`, `dosage_basis`, `nearest_competitor`, `n_shared_with_nearest`, `status` |
| `separation.tsv` | `level`, `group_a`, `group_b`, `n_shared`, `n_only_a`, `n_only_b`, `jaccard`, `note` |
| `marker_counts.tsv` | `sample`, `kmer`, `status`, `target_class`, `finest_level`, `gc_count`, `count`, `censored`, `depth_denominator`, `n_controls_in_bin`, `gc_fallback`, `normalised` |
| `control_depth.tsv` | `sample`, `gc_count`, `n_controls`, `median`, `q1`, `q3`, `depth_used`, `n_controls_used`, `fallback` |
| `sample_copy_estimates.tsv` | `sample`, `level`, `group`, `target_types`, `target_classes`, `estimator`, `estimate`, `scale`, `n_members_reference`, `n_copies_covered`, `n_markers_eligible`, `n_markers_missing`, `n_markers_censored`, `n_markers_used`, `n_regions`, `n_tracts`, `n_nonoverlap_markers`, `region_q1`, `region_q3`, `region_min`, `region_max`, `control_depth_global`, `n_controls`, `control_centre`, `control_zero_rule`, `status`, `qc_flags`, `note` |
| `mixture_components.tsv` | `component`, `n_copies_merged`, `estimate`, `status`, `residual_rms` and the group keys; empty when no group needs a mixture |
| `RESULT_STATE_per_fish_x_target.tsv` | `sample`, `target`, `level`, `group`, `policy`, `unit`, `n_units_reference`, `n_words_testable`, `count_sum`, `expected_count_at_reference_dosage`, `expected_count_one_unit`, `dosage_estimate`, `share_words_seen`, `NEG_n_words`, `NEG_share_words_seen`, `NEG_floor_count_p99`, `NEG_floor_dosage_p99`, `dosage_upper_bound_95`, `control_depth`, `n_controls`, `sample_checks_caller`, `sample_checks_caller_pass`, ..., `result_state`, `state_flags`, `result_text` (full list: `INTERFACE.md` 5.1) |
| `RESULT_STATE_summary_target_x_state.tsv` | `target` and one count column per state |
| `RESULT_STATE_class_notes_per_target.tsv` | `target`, `n_fish`, `cohort_median_dosage`, `class_low_in_cohort`, `n_<state>` per state, `class_note` |
| `FOLLOWUP_trigger_table.tsv` | the state row of every fish x target in a trigger state |
| `FOLLOWUP_not_followed.tsv` | `sample`, `target`, `result_state`, `followed`, `reason` |
| `export/*` | section 6 and `INTERFACE.md` 5.2 |

### 3.4 Word states and status words

Word `status` in `marker_panel.tsv` / `marker_candidates.tsv` (`nkmer/markers.py`, step 5):

| Word state | Meaning |
|---|---|
| `ACCEPT` | specific to one group at some level and clean (no off-target, competitor, exclusion or rejected quality flag) |
| `SHARED` | clean, but carried by more than one group at every level |
| `CONTROL_OK` | control word: one control target, one occurrence in the reference, reference count as expected |
| `CONTROL_REJECTED` | control word that fails one of these (reason `control_ref_count_not_expected`, `control_kmer_repeated_in_controls`) |
| `OUT_OF_BACKGROUND` | no carrier copy in the background haplotype(s) (`--background`) |
| `REJECT` | every other screened word; `reason` lists why (`off_target`, `homopolymer`, `low_complexity`, `competitor:<labels>`, exclusion source) |
| `UNSCREENED` | no reference given: specificity is not claimed |

Group `status` in `resolvability.tsv`: `RESOLVED` (specific words in at least the minimum number of regions),
`FRAGILE` (at least one specific word, fewer regions), `UNRESOLVED` (no specific word).

`status` in `sample_copy_estimates.tsv` (`nkmer/dosage.py`):

| Status | Meaning | Export state |
|---|---|---|
| `ESTIMATED` | dosage of the group from its words | value |
| `ESTIMATED_SUBSET_OF_COPIES` | dosage of the marked copies only, not of the whole group | `NOT_TESTABLE` |
| `DETECTED` / `NOT_DETECTED` | `copy_presence` estimator: read support / no read support for the assembled sequence of the copy (never "absent") | value / `NOT_FOUND` |
| `UNRESOLVED` | the group has no specific word | `NOT_TESTABLE` |
| `NO_CORE_MARKER`, `NO_MULTICOPY_MARKER`, `NO_ELIGIBLE_MARKER` | the estimator needs a word kind the group does not have | `NOT_TESTABLE` |
| `NOT_COUNTED` | words exist but none was counted in this read set (missing, not zero) | `NOT_ASSESSED` |
| `EXCLUDED_FROM_COPY_MATCHING` | `no_copy_matching = yes` | `NOT_TESTABLE` |

`mixture_components.tsv`: `MIXTURE_ESTIMATED` (component solved), `NOT_IDENTIFIABLE` (components cannot be separated
with these words).

Result states (`RESULT_STATE_*.tsv`, SPEC section 3): `DOSAGE_ESTIMATED`, `LOW_RELATIVE_TO_COHORT`, `LOW_SIGNAL`,
`NOT_FOUND`, `NOT_FOUND_JUNCTION_SUPPORTED`, `NOT_TESTABLE`. A control depth under 5 makes the low rows
`NOT_TESTABLE`. `NOT_FOUND` is never "absent".

Missing values: `NA` in an export is missing, with `state` and `missing_reason`; it is never 0. A count of 0 is a
measurement (`NOT_DETECTED`, `NOT_FOUND`), written as 0 only where the words were counted.

Note on NEG- words: the result state needs NEG- words (targets of class `NEGATIVE`) to set the floor of each fish.
A panel without them gives `NOT_TESTABLE` with the flag `NEG_FLOOR_NOT_BELOW_LOW_CUT` on every row. Note on small
panels: the defaults ask for >= 100 testable words and an expected count of >= 30 for one unit; a small group is
`NOT_TESTABLE` with the flag that names the check.

### 3.5 Controls that run by default (WL142 MS25) [EXPERIMENTAL]

`discover` and `dosage` plan every control before any counting (`kweave_measure/controls.py`) and write
`CONTROL_PLAN.tsv` into `--out`. Each control has one state: `RUN`, `NOT_RUN` (switched off with a reason, or its
input is missing; it can never pass) or `NOT_APPLICABLE` (it does not apply to this target class; this is not a pass).

| default | what happens without an option |
|---|---|
| GC-matched single-copy controls in >= 2 independent sets (C01) | rows of `target_class SINGLE_COPY`, set from the column `control_set`; one set gives C01 `NOT_RUN` with the reason; no control at all stops the run |
| GC matching of the normaliser | on; `--no-gc-match` sets C01 `NOT_RUN`, writes `normalisation = not GC-matched` and `[EXPERIMENTAL]` into every estimate row |
| NEG- absent words (C05) | added when the table has no `NEGATIVE` row: 50 random sequences of 300 bp, base GC 0.40, `numpy default_rng(20261218)` (`default_controls/targets_with_default_controls.tsv`); words found in the reference are dropped by discover |
| NEG- control split (C03), held-out controls (C04) | computed from the control words |
| array / high-copy targets (`target_type repeat_unit` / `tandem_array`, or `--array-classes`) | C20 multi-copy controls (`target_class MULTI_COPY_CONTROL`; `NOT_RUN` with the reason when absent), C21 context separability, C22 off-locus mask, C23 repeat-embedded exclusion panel, C24 saturation, C25 spacer / junction words |
| C15-C17 | `RUN` when a class has >= 2 copies, else `NOT_APPLICABLE`; their pass rules stay open (author) |

Switch a control off only with a reason: `--no-control C05=<reason>` (repeatable). The reason is in the plan header and
in the column `default_controls_not_run` of `sample_copy_estimates.tsv`; the rows carry `controls_maturity
[EXPERIMENTAL]`. `--min-control-sets` (default 2) sets the number of independent control sets. A switch without a
reason, and a table without single-copy controls, stop the run with a message.

`gate --control-plan CONTROL_PLAN.tsv` enters every C01-C19 control that did not run as `NOT_TESTED`; such a control
cannot be allow-listed (`--allow-not-tested` is ignored for it, with a message), so the call is `FAIL`.

The full table of the 27 control types, with the gate id (C20-C27 are proposed ids) and the pass rule as written:
`python nkmer_cli.py measure controls --out <dir>` (`CONTROLS_INVENTORY.tsv`).

    python nkmer_cli.py dosage --targets t.tsv --reference ref.fa --reads F1=r.fq.gz --out run1 \
        --no-control C05=<reason>

## 4. Result states from a table (no reads)

```text
python -B nkmer_cli.py states --metrics metrics.tsv [--depth depth.tsv] [--junction junction.tsv] \
        [--pedigree fish_table.tsv] [--annotation features.tsv] [--reference ref.fa] [--out out/]
```

`metrics.tsv` = the rows of `result_state.target_metrics` (frozen panel) or `metrics_from_catalogue`. In Python:

```python
import nkmer
from nkmer import result_state as RS, report, export

rows = [RS.target_metrics(fish, words, counts[fish], control_gc, control_counts[fish], neg_counts[fish], units,
                          sample_checks={"C03": True}) for fish in fishes]       # one fish at a time
out = report.result_report(pd.concat(rows), depth=depth_table, pedigree="fish_table.tsv")
report.write_report(out, "out/")
export.export_all("out/export", states=out["states"], annotation=features, pedigree="fish_table.tsv")
```

Reading a state row: `result_state`, `state_flags`, `result_text`. `NOT_FOUND` rows read "not found: dosage < x": x is
the dosage still compatible with a count at the NEG- floor. Use that wording; a state is a statement about these words
in these reads.

The labels of the tables written on 7 Dec 2026 (one `LOW_SIGNAL` label, no class-level note) come back with
`RS.Params(legacy_low_labels=True)`.

## 5. Follow-up of low rows

`dosage` writes `FOLLOWUP_trigger_table.tsv` and `FOLLOWUP_not_followed.tsv`, but it does NOT count tiling words and
does not keep read records: every triggered row of a `dosage` run is in `FOLLOWUP_not_followed.tsv` with the reason
"{missing runtime dependency}". The counting pass is the `followup` command.

### 5.1 `followup` command

```text
python -B nkmer_cli.py followup --states out/RESULT_STATE_per_fish_x_target.tsv \
        --target-intervals target_intervals.tsv --reference ref.fa \
        --bam FISH1=FISH1.bam [--reads FISH2=f.fq.gz] [--cram FISH3=x.cram --cram-reference ref.fa [--samtools P]] \
        [--control-depth control_depth.tsv] [--pedigree covariates.tsv] [--policy P] \
        [--pad 300000] [--step 200] [--per-tile 3] [--threads 2] [--no-share-rule] --out followup/
```

1. `followup_plan` reads the triggered rows of `--states` and `--target-intervals` (`target`, `contig`, `start0`, `end`:
   one row per assembled copy or interval) and builds the tiling words (one tile every `--step` bp, `--per-tile` words
   per tile, `--pad` bp of flank each side) and the regions whose records are kept.
2. One counting pass per fish over its read set counts the tiling words and keeps the placed records that overlap a
   plan region (secondary / supplementary dropped). Records are `(flag, ref, pos0, mapq, cigar, seq, qual, name)`.
3. `default_followup` writes the tables through `report.write_report`.

Control depth: the `control_depth` column of `--states`, or `--control-depth` (`sample`, `control_depth`). A fish without
reads or without control depth is named in `FOLLOWUP_not_followed.tsv` with the reason; nothing is guessed.
`--no-share-rule` follows a target even when it is in a trigger state in at least half of the fish (the class-level
note otherwise holds it back).

Outputs: `FOLLOWUP_not_followed.tsv` (read first), `FOLLOWUP_not_covered_intervals.tsv` (`at_target`,
`interval_state`, tested-tile density, chance columns), `FOLLOWUP_junction_rows.tsv`, the plan files
`FOLLOWUP_plan_tiling_words.tsv`, `FOLLOWUP_plan_tiles.tsv`, `FOLLOWUP_plan_spans.tsv`, and
`FOLLOWUP_pass_summary.tsv` (per fish: `sample`, `records_read`, `records_kept`, `placement`, `tiling_words`, `tiling_words_found`, ...).
Label: `cli:followup` and `step:followup_counting_pass` `[EXPERIMENTAL]`.

### 5.2 In Python

```python
from nkmer import followup as FU
plan = FU.followup_plan(targets_spans, "ref.fa", FU.reference_counter("ref.fa"))    # tiling words + regions to keep
out = report.result_report(metrics, pedigree=ped, followup=dict(plan=plan, tile_counts={fish: counts}, records={fish: records},
                                                                 control_depth={fish: depth}, reference="ref.fa"))
```

`nkmer.followup_pass.counting_pass(records, plan, k)` is the pass the command uses.

Limits to keep in mind when reading intervals: no breakpoint is known to the base unless a junction is placed; a tile
not covered in the comparison fish says nothing; at a flank word mean under 3, intervals under 10 kb are
`NOT_DECIDABLE_AT_DEPTH`; the chance check carries no information at a flank not-covered share under about 0.10; one
junction is one site, so at a control depth near 6 a fish that carries the junction on one haplotype can miss the
criterion by sampling.

## 6. Exports for GWAS, QTL and breeding analyses

```text
python -B nkmer_cli.py export --states out/RESULT_STATE_per_fish_x_target.tsv [--estimates out/sample_copy_estimates.tsv] \
        [--annotation features.tsv] [--pedigree <BroodLink exports/covariates.tsv>] [--reference ref.fa] [--min-fish 3] [--dosage-ranges] \
        [--gate gate/gate_C01_C19.tsv] [--gate-rule withhold_failed|flag|withhold_not_pass] \
        [--policy P] [--estimator E] [--control-set C] [--assembly-version v1.0.2] \
        [--run-id R] [--count-store-md5 M] [--panel-md5 P] [--pedigree-fish-column fish_id] \
        [--family-membership membership.tsv --membership-registry registry.tsv [--membership-min-share x]] [--out out/export]
```

The pedigree (fish table: family, CC, population) comes from BroodLink (`exports/covariates.tsv`); KWeave has no
pedigree builder and never infers a family.

`states` and `dosage` take the same `--gate`, `--gate-rule`, `--policy`, `--estimator`, `--control-set`,
`--assembly-version` (default: `assembly_version` of `nkmer_paths.json`, printed with its source).

- A `--reference` other than the one in `nkmer_paths.json` needs `--assembly-version` (0.4.2). The reference path and its
  sha256 go into the provenance inputs; the sha256 is read from a `SHA256SUMS` file beside the reference (stated as
  read, never recomputed).
- `--run-id`, `--count-store-md5`, `--panel-md5` bind the gate to the run: a gate table that carries one of these columns
  (or `assembly_version`, `panel_version`, `panel_reference_sha256`) with another value is refused.
- A gate table must carry at least one binding column (`assembly_version`, `panel_*`, `run_id`, `count_store_md5`):
  otherwise the export is refused (`--require-bound-gate`, default ON). `--no-require-bound-gate` applies it as UNBOUND
  (quality `PASS_UNBOUND`, header `# gate: UNBOUND`, maturity lowered).
- `--family-membership` (a copy -> family table) needs `--membership-registry` (a row with `path`, `md5`,
  `copy_column`, `family_column`, `id_space`, `membership_basis`, `method_reference`). The table is checked against its
  registered md5 before use; a changed or unregistered table is refused ("--family-membership refused: ..."). Copy
  ids are the export copy keys `<haplotype>:<gene id>`. `--membership-min-share` sets the share of a family's copies
  that must be present for a family row.
- Fish ids must be printable ASCII without white space and without `;` `,` `=`; they are never rewritten.
- `--pedigree-fish-column` names the fish column when the pedigree has both `fish_id` and `sample` with different values
  (otherwise refused).
- Fish absent from the pedigree get `unassigned` with the reason in `covariates.tsv` `group_reason`; they are counted in
  the manifest and never form a group in `group_summary.tsv`.
- With a selection (`--policy` ...), a fish x feature cell without that combination is written as `NOT_ASSESSED`
  (`tool_state NO_ROW_FOR_SELECTED_COMBINATION`), never dropped; the count is in the manifest and the header.
- A table with several policies / estimators / control sets per fish x feature (the cohort table) is refused until you
  name one combination (`--policy`, `--estimator`, `--control-set`) or mark one per cell with a column
  `export_default = yes`. Input order never decides (0.4.1).
- Without `--gate` every value is exported with quality `GATE_NOT_RUN`; with it, a value of a failed gate is withheld
  (`NOT_TESTABLE`, default) or flagged (`--gate-rule flag`). When a fish row and an all-fish row both apply, the
  lowest holds unless the gate table declares `precedence`. A member FAIL reaches its parent feature (`FAIL_MEMBER`).
  `group_summary.tsv` / `fixed_differences.tsv` use only rows that pass the gate rule (`n_used`, `n_withheld_by_gate`).
- Every TSV starts with `#weave-provenance`, `# coordinates` and `# maturity` lines: read with `comment="#"`.
- No VCF is written when no feature has coordinates (`EXPORT_MANIFEST.json` -> `files_not_written`).

| Use | File |
|---|---|
| quantitative predictor per fish (any tool that reads a table) | `dosage_matrix.tsv` or `dosage_long.tsv` (`value`; `NA` = missing, see `state` + `missing_reason`) |
| presence class per fish | `state_matrix.tsv` (contract state) |
| carry the features beside variants | `dosage.vcf` (`FORMAT GT:VAL:UB:ST:EST:FT`; the dosage is in `VAL`, there is no `DS`) |
| covariates | `covariates.tsv` (`family`, `cc`, `population`, control depth, QC counts) |
| family structure | `samples.fam` |
| aggregation tests by gene, domain, cluster, HOG, gene family, inversion | `sets_plink.set`, `sets_regenie.*`, `feature_sets.tsv` |
| per family / CC / population | `group_summary.tsv`, `fixed_differences.tsv` |
| copy feature -> panel copy id | `feature_crosswalk.tsv` |

Export columns (fixture run): `dosage_long.tsv` = `fish_id`, `feature_id`, `feature_level`, `native_id`, `value`,
`value_type`, `unit`, `estimator`, `state`, `missing_reason`, `tool_state`, `quality`, `call_gate`, `upper_bound_95`,
`estimate_before_state`, `n_copies_covered`, `n_copies_reference`, `note`, `flags`, `control_depth`, `policy`,
`control_set`, `source_tool`; `feature_annotation.tsv` = `feature_id`, `feature_level`, `native_id`, `contig`,
`start0`, `end`, `strand`, `haplotype`, `n_contigs`, `parent_feature_id`, `gene`, `domain`, `cluster`, `hog`,
`gene_family`, `inversion`, `satellite_array`, `unit`, `n_units_reference`, `n_words`, `k`, `estimator`, `value_type`,
`panel_version`, `assembly_version`, `source_tool`; `covariates.tsv` = `fish_id`, `family`, `cc`, `population`,
`group_reason`, `broodstock_family`, `network_component`, `n_features`, `n_features_with_value`, `control_depth`,
`n_<state>` counts, `n_controls`, `sample_checks_caller`, `sample_checks_caller_pass`; `group_summary.tsv`,
`fixed_differences.tsv`, `feature_sets.tsv`, `feature_crosswalk.tsv`, `vcf_not_exported.tsv`: `INTERFACE.md` 5.2.

Do not: read `VAL` as a genotype dosage between 0 and 2; replace `NA` by 0; treat `fixed_differences.tsv` as a
population statement (it is "no tested fish of this table contradicts it", with n per group in the row); use a value
whose `quality` is not `PASS` without saying so.

ArchWeave targets (CR-87-4): the ArchWeave target table has the `nkmer` target schema, so `nkmer_cli.py discover
--targets <ArchWeave targets.tsv>` and `nkmer_cli.py dosage --targets <ArchWeave targets.tsv> --reads|--bam|--cram ...`
count it. Not run yet. There is no estimator for a unit array from its units and junctions (CR-87-7): array cells are
NOT_ASSESSED until one is defined.

## 7. Gate table C01-C19 from stored tables (`gate` command)

```text
python -B nkmer_cli.py gate --sample FISH1 --ledger <stored gate.tsv of the counting run> --carry C01-C10 \
        --mapq-rows mapq.tsv --kmer-rows kmer.tsv --depth-rows depth.tsv \
        --c12-pair ratio_of_sums:<depth estimator>:MAPQ0_included \
        --parity parity.tsv [--parity-read-source full] --spike-controls spike.tsv [--spike-seed 0] \
        --panel-dir <panel> --level family --unit-level copy --holdout-fraction 0.1 [--holdout-reps n] [--holdout-seed s] \
        --lineage-level lineage --filter-record C18.tsv [--word-classes classes.tsv] \
        --not-tested C19=<reason> [--allow-not-tested C19=<author decision>] \
        --panel-reference-sha256 <sha> --approved-reference-sha256 <sha> --assembly-version <v> --run-id <R> \
        [--count-store-md5 M] [--panel-md5 P] [--panel-version V] [--policy P] [--target T] --out gate/
```

Which controls the command computes:

| Controls | Where the row comes from |
|---|---|
| C01-C10 | carried from the stored ledger of the counting run (`--ledger` + `--carry`); a carried row is checked: status `RUN` / `NOT_TESTED`, a `RUN` row has `where` and a result `PASS` / `FAIL` / `REPORTED`; a rule control cannot be `REPORTED`; fixture evidence is refused for a real fish |
| C11-C18 | COMPUTED by this command from the stored tables (`nkmer/gate_controls.py`): C11 MAPQ side by side, C12 k-mer vs depth pairs, C13 parity cells, C14 POS- composite spikes, C15 leave-copy-out, C16 leave-group-out, C17 leave-lineage-out, C18 filter record |
| C19 | never computed (long-read pass not run): `--not-tested C19=<reason>` or carried |

A control with no input is `MISSING`; a control given twice (carried and computed, or declared twice) stops the command.
Each row has `run_state` (`RUN` / `NOT_RUN`), `control_source`, `computed_by_this_command`. A `NOT_RUN` row is never
`PASS` (asserted). Gate states: `PASS`, `PASS_REPORTED`, `FAIL_RULE`, `FAIL_MISSING`, `FAIL_NOT_TESTED`,
`ALLOWED_NOT_TESTED` (only through `--allow-not-tested`, which forgives `NOT_TESTED`, never a failed rule).

Outputs in `--out`: `gate_C01_C19.tsv` (columns: `INTERFACE.md` 5.3) and the side tables
`C11_MAPQ_side_by_side.tsv`, `C12_kmer_vs_depth_pairs.tsv`, `C12_kmer_and_depth_one_table.tsv`,
`C13_parity_cells.tsv`, `C14_POS_composite_spikes.tsv`, `C15_leave_copy_out.tsv`, `C16_leave_group_out.tsv`,
`C17_leave_lineage_out.tsv`. The gate table carries the binding columns, so `export --gate gate/gate_C01_C19.tsv` with
the same `--assembly-version` / `--run-id` binds it. `--planted` marks a fixture run (refused as evidence for a real
fish). Label `cli:gate` `[TESTED]` (planted tests). C12 (depth rows), C14 at MAPQ >= 20 and the pass rule of C15-C17 are open decisions
(section 15): the command applies the rule text the code holds now (C15-C17 reported, no pass rule).

`pilot/wl70_gate_c11_c19.py` is the earlier driver used on the stored cohort counts (lane paths; history).

## 8. Other `nkmer` commands

| Command | Example | Output |
|---|---|---|
| `profile` | `nkmer_cli.py profile --fasta seqs.fa [--ks 11,15,21,25,31] [--out profile.tsv]` | one row per sequence pair x k: `a`, `b`, `k`, `len_a`, `len_b`, `windows_a`, `windows_b`, `n_distinct_a`, `n_distinct_b`, `n_shared`, `jaccard_set`, `jaccard_multiset`, `containment_a_in_b`, `containment_b_in_a` |
| `spectrum` | `nkmer_cli.py spectrum --fasta small.fa [--k 31] [--buckets 16] [--max-mb 50] [--out spectrum.tsv]` | `label`, `multiplicity`, `n_distinct_kmers`, `n_occurrences`; a FASTA over `--max-mb` Mb is refused (whole-genome spectra are not this command's job) |
| `rebuild` | `nkmer_cli.py rebuild --targets t.tsv [--targets-fasta seqs.fa] --reference new.fa [--old-reference old.fa --old-panel old_out/] [--mask-bed m.bed] [--haplotype n=p] [--k 31] [--cache-dir C] --out new_out/` | the catalogue tables of `discover` on the new reference + `run_manifest.json`; with `--old-panel` the word-state comparison (printed and written). Interval targets need identical `.fai` names and lengths (else `PanelReferenceError`: lift the targets first) |
| `throughput` | `nkmer_cli.py throughput [--mb 0.5] [--k 31] [--markers 20000]` | printed speeds (MB/s, 1 thread and all threads) and an arithmetic projection; thread count must not change the result (asserted) |
| `cram-plan` | `nkmer_cli.py cram-plan --file x.cram --reference ref.fa [--sample S] [--regions-bed r.bed [--pad n] [--unmapped]] [--drop-flags 0x900] [--require-flags F] [--samtools-threads 6]` | prints, as JSON, the WSL samtools command, the read source, the stream filter, `source_id` and whether an index is needed; runs nothing |
| `crosshap` | `nkmer_cli.py crosshap --inputs <folder> [--reference ref.fa] [--k 17,21,31] [--bases cds,gene_span] [--contigs a,b] [--plan] --out out/` | cross-haplotype copy words (SPEC section 13). `--inputs` holds `copies.tsv`, `cds_segments.tsv`, `clusters.tsv`, `catalogue_pairs.tsv`, `cluster_labels.tsv`, `anchor_pairs.tsv`, `INPUTS_md5.tsv`, built by `pilot/crosshap_inputs_2026-12-17.py` (lane input builder; its paths are lane paths). `--plan` computes nothing; `--derive-from` reuses a finished run's counts |
| `selftest` | `nkmer_cli.py selftest` | PASS / FAIL on the fixture |
| `settings` | `nkmer_cli.py settings` | every setting, its value and whether it is an existing value or a proposal |
| `control-matrix` | `nkmer_cli.py control-matrix` | the 19 controls with their rule text |
| `maturity` | `nkmer_cli.py maturity [--out docs/MATURITY.tsv] [--markdown]` | the label table |

## 9. `aamultik` (`multik.py`) and `otosynteny` (`oto.py`)

```text
python -B multik.py [selftest]                                    self-test on the synthetic fixture
python -B multik.py profile   --fasta proteins.faa --pairs pairs.tsv --out out/
python -B multik.py legacy-j4 --fasta proteins.faa --pairs pairs.tsv --out out/
python -B multik.py calibrate --fasta proteins.faa --reference-pairs reference_pairs.tsv --out ref/
python -B multik.py rank      --fasta proteins.faa --candidates candidates.tsv --reference ref/ --out out/
python -B multik.py sixframe  --queries queries.faa --dna windows.fa [--cases cases.tsv] --out out/
python -B multik.py fixture --write [--update-expected]          regenerate the fixture files (deterministic)
python -B multik.py settings [--set key=value]
```

| Command | Output columns (fixture run) |
|---|---|
| `profile` | `pair_profiles.tsv`: `pair_id`, `seq_a`, `seq_b`, `family`, `seq_type`, `k`, `len_a`, `len_b`, `length_ratio`, `windows_*`, `valid_*`, `skipped_*`, `distinct_*`, `shared_distinct`, `sum_min`, `sum_max`, `jaccard_set`, `jaccard_multiset`, `containment_a_in_b`, `containment_b_in_a`, `containment_set_a_in_b`, `containment_set_b_in_a`, `k_status`, `lowcomp_a`, `lowcomp_b`, `flags`; `pair_summary.tsv`: one row per pair, the measures as `<measure>_k<k>` columns |
| `legacy-j4` | `legacy_j4.tsv`: the pair columns + `legacy_j4_distinct_set`, `mode` (distinct-set 4-mer Jaccard of the earlier scripts) |
| `calibrate` | `family_splits.tsv` (`family`, `split`), `reference_pairs.tsv` (+ `split`, `stratum`, `flags`), `pair_profiles_reference.tsv`, `reference_vectors.tsv` (one row per pair, one column per measure x k), `reference_profiles.tsv` (`stratum`, `backoff_level`, `label_class`, `measure`, `k`, `n_pairs`, `n_assessed`, `p05`, `p25`, `median`, `p75`, `p95`, `usable`, `reference_version`) |
| `rank` | `candidate_rankings.tsv` (`method`, `query_id`, `candidate_id`, `rank`, `score`, `margin_to_next`, `ambiguity`, ..., `is_true`, `flags`), `benchmark_comparison.tsv` (`method`, `task`, `metric`, `value`, `ci_low`, `ci_high`, `n`, `split`, `note`), `changed_matches.tsv`, `pair_profiles_candidates.tsv`; prints the benchmark decision |
| `sixframe` | `sixframe_candidates.tsv`: `case_id`, `query_id`, `window_id`, `row_type`, `seg_id`, `strand`, `frame`, `start0`, `end0`, `query_len`, `seg_len_aa`, `flags`, then `containment_query_in_target_k<k>`, `containment_target_in_query_k<k>`, `jaccard_multiset_k<k>`, `jaccard_set_k<k>` |

Measures: `jaccard_set` = shared distinct k-mers / union of distinct k-mers; `jaccard_multiset` = sum of minimum
counts / sum of maximum counts; `containment_a_in_b` = share of A's k-mer occurrences found in B (multiset);
`containment_set_a_in_b` = the same on distinct k-mers; `containment_min` / `containment_max` = the smaller / larger
of the two directions; J4 (`legacy_j4_distinct_set`) = `jaccard_set` at k = 4. The full definitions and the low-complexity rule are in
`aamultik/profiles.py`; the thresholds are proposals (`aamultik/settings.py`). In `candidate_rankings.tsv`
(`aamultik/calibrate.py rank_candidates`): `rank` 1 = best (0 = not scored); `margin_to_next` = score minus the next
candidate's score; `ambiguity` (one value per query) = `NOT_SCORED`, `SINGLE_CANDIDATE`, `AMBIGUOUS_TIE` (top two
equal), `AMBIGUOUS_MARGIN` (top-1 minus top-2 under the settings margin, a proposal) or `separated`. A score alone does not establish
orthology. A run whose inputs come from the fixture is marked `input_kind = fixture` in its manifest.

```text
python -B oto.py [selftest]                       self-test on the planted fixture
python -B oto.py real   [--out DIR] [--paths FILE.json]   the one-to-one orthologue pairs, existing tables only
python -B oto.py post   [--out DIR]               exact J4 check + block direction from the tables in DIR
python -B oto.py figure [--out DIR]               supplementary figure + source data from the tables in DIR
python -B oto.py settings
```

`oto.py real` resolves every input from the `PATHS` block of `otosynteny/real.py` (keys `pairs`, `id_map`,
`proteome_gar`, `proteome_mac`, `gff_gar`, `gff_mac`, `orthogroups`, `gaps_gar`, `gaps_mac`, `excluded_bed`,
`rbh_gar_vs_mac`, `rbh_mac_vs_gar`, `genespace_synhits`, ...); those defaults are the development machine's paths. On
another machine give a JSON file with the same keys through `--paths` (any key replaces the default). Microsynteny
supports an orthologue assignment; it does not prove it.

## 10. Tests

```text
python -B tests/run_package_tests.py L09s     nkmer, all 26 test files, one pytest process per file (each under 5 min)
python -B tests/run_package_tests.py L07      aamultik + otosynteny
cd lanes/L09_nucleotide_kmer_engine/code && python -B -m pytest tests/test_wl142_commands.py -q -p no:cacheprovider
```

The runner skips a command when free memory is under 1.2 GB (`--min-free-mb`). Results: `docs/TEST_RESULTS_<date>.tsv`.
The current count is the newest `docs/TEST_RESULTS_<date>.tsv` (18 Dec 2026 for 0.4.4); counts in older files or in
`CHANGES.md` cover other file sets on other dates and are history. One test skips by design when samtools is absent
(section 3.2).

## 11. Troubleshooting

| What you see | Cause | What to do |
|---|---|---|
| every row `NOT_TESTABLE`, flag `NEG_FLOOR_NOT_BELOW_LOW_CUT` | no NEG- words in the panel | add targets of class `NEGATIVE` |
| `FEWER_THAN_100_TESTABLE_WORDS` | small group | report at a coarser level, or pass `Params(min_words=...)` and state it |
| `FOLLOWUP_not_followed.tsv`: "{missing runtime dependency}" | `dosage` does not run the counting pass | run `nkmer_cli.py followup` (section 5.1) |
| "class-level note, no default follow-up" | the target is in a trigger state in at least half of the fish | read `RESULT_STATE_class_notes_per_target.tsv`; `followup --no-share-rule` forces the follow-up |
| `vcf_not_exported.tsv` lists a feature | no coordinates, or members on several contigs | give `--annotation` with an interval; the feature is in the long table |
| `PanelReferenceError` / `ReferenceMismatchError` | panel and reference sha256 differ, or the CRAM header is not the `.fai` of `--cram-reference` | rebuild the panel on that reference (`rebuild`); decode a CRAM with the FASTA it was aligned to |
| "samtools ... not found {missing runtime dependency}" | no samtools | install samtools, or give `--samtools` / `NKMER_SAMTOOLS` |
| `KeyError: <target>: seq_id ... is not in None` | sequence-only targets without their FASTA | add `--targets-fasta` |
| `ValueError: ... rows in a missing state carry a value` | an edited table breaks the export rule | restore `NA` for the missing states |
| gate: "given twice" | a control both carried and computed, or declared twice | give each control one source |

## 12. Citing

`CITATION.cff` (published snapshot 0.1.1-pre, DOI 10.5281/zenodo.24764871). The branch is not released; `nkmer`
0.4.4 is the code version of this branch.

## 13. Maturity labels

```text
python -B nkmer_cli.py maturity [--out table.tsv] [--markdown]
```

Every step, export and command has one label: `[TESTED]`, `[EXPERIMENTAL]` or `[METHOD NOT YET CORRECT]` (table:
`SPEC.md` section 12, `docs/MATURITY.tsv`). Each command prints its label when it starts. Read the `maturity` field of
`EXPORT_MANIFEST.json` and `RESULT_REPORT_parameters.json` before using a file: the long table, the matrices, the
annotation and the covariates are `[TESTED]`; the VCF and the set files are `[EXPERIMENTAL]` (not yet read by an
independent parser); the interval rule, the chance check and the depth guard of the follow-up are `[EXPERIMENTAL]`
(chosen constants; the chance check gives no information at cohort depth); the native CRAM route and the `followup`
counting pass are `[EXPERIMENTAL]`. One step is `[METHOD NOT YET CORRECT]`: region-first extraction as the read source
of a dosage (`cram-plan --regions-bed` warns); use full decode for dosage.

## 14. Paths files on a new machine

```text
cd lanes/L09_nucleotide_kmer_engine/code
copy nkmer_paths.template.json nkmer_paths.json          (cp on Linux / macOS)
cd lanes/L07_multik_protein_matcher/code
copy multik_paths.template.json multik_paths.json
```

Replace every `<...>` value and delete the keys you do not use. `nkmer_paths.json` keys: `reference` (FASTA with
`.fai`), `reference_sha256` (from the release's `SHA256SUMS`), `assembly`, `assembly_version`, `frame`, `haplotypes`
(name -> contig prefix; remove for a single-haplotype reference), `background`, `exclude_bed`, `exclude_fasta`,
`cache_dir`. Every key is optional: a command-line argument or `NKMER_REFERENCE`, `NKMER_CACHE`,
`NKMER_ASSEMBLY_VERSION` wins. `multik_paths.json` keys = the argument names of `multik.py` (`fasta`, `pairs`,
`reference_pairs`, `candidates`, `reference`, `queries`, `dna`, `cases`, `out`). `nkmer_cli.py settings` and
`multik.py settings` print each resolved value and its source. The `pilot/` scripts hold the lane's own paths; they are
history and are not read by the commands.

## 15. Open decisions (not decided here)

The question, the present behaviour and what a user can do meanwhile are written out in `SPEC.md` section 10.

| Item | What the code does now |
|---|---|
| WL70-Q5: C12 needs a depth estimate where no depth row exists | C12 `FAIL_NOT_TESTED` without depth rows; give your own `--depth-rows` or declare C12 not tested; never fill a depth value |
| WL70-Q7: pass rule for C15-C17 (leave-copy / group / lineage out) | reported controls (`PASS_REPORTED`), no pass rule; `PASS_REPORTED` is not a passed test |
| WL70-Q8: are MAPQ >= 20 policies reportable (C14) | C14 `FAIL_NOT_TESTED` at MAPQ >= 20; those estimates are `[EXPERIMENTAL]` |
| VCF ALT `<KDOS>` vs `<FEATURE>` | `<KDOS>` is written; the value is in FORMAT `VAL` either way |

## 16. Worked examples from earlier real runs

- Cohort CRAM k-mer copy number (lane WL51, 5-8 Dec 2026): the `nkmer` engine (cohort panel configuration of 1 Dec,
  frozen union of 1,541,182 31-mers) counted whole CRAMs of tier-1 hatchery fish through the WSL route:
  `samtools view -@6 -F 0x900 -T <assembly LG FASTA> -` with `REF_PATH=/nonexistent REF_CACHE=/nonexistent`, full
  decode, header `@SQ` checked against the `.fai` before decoding. 30 new fish were counted and estimated by 8 Dec
  (COMPUTED; 67-187 M records per fish), beside the 30 fish of the 1 Dec cohort run. Controls: single-copy control
  words by GC class (two control sets), NEG- control splits (EXPECTED 1; 0 cells outside 0.8-1.2 in the first report),
  NEG- absent words (share seen 0.0). Gate: FAIL for every fish, `FAIL_NOT_TESTED` on C11-C19 only (the controls the
  `gate` command now computes from stored tables). The POS- regression recount of a cohort fish was not run. The native
  route of section 3.2 issues the same samtools call without WSL; equivalence on a real CRAM is not yet tested
  {execution version}.
- 5S rDNA k-mer pilot (lane WL01, 28 Nov - 9 Dec 2026): 5S gene / junction / spacer and 45S word panels were built on
  the assembly (panel root of 1,005,105 words with the shared control and NEG- words). The read pass of the 60-fish
  set was PREPARED, NOT RUN as of 9 Dec (it waited for the cohort counting run and the author's go); the in-repository
  `pilot/pilot_5S_miR430.py reads` likewise prints its plan and counts nothing. So the 5S runs give the panel route, not
  a counted read set.

## 17. Measurement line: `nkmer_cli.py measure <command>` (WL142 MS25) [EXPERIMENTAL]

Ported from the lane code of WL57 (KWeave v0.2: identifiability, region estimate, calibration) and WL58 (evidence,
sufficiency, precision, formula interface, cluster reports), plus WL59 (two-group relationships) and WL04 (depth
dosage). Every command reads tables you give it (no lane path, no organism, no family name in the code), writes a run
record `RUN_RECORD_<command>.json` (inputs with md5, parameters with seeds, versions) and a provenance header in every
table. `--help` on each command lists the columns. Release policy (v0.2): dosage, power and cross-information outputs
are NOT FOR RELEASE until a calibration of record exists; `passport` says so per library. Estimates are copy
equivalents relative to the reference, never copy numbers.

| command | input tables | main output | lane |
|---|---|---|---|
| `controls` | target table | `CONTROLS_INVENTORY.tsv`, `CONTROL_PLAN.tsv` | WL51 / WL57 / WL01 |
| `identifiability` | words (word, region), incidence (word, copy, mult) [, spans, sets] | marker resolution matrix and summary, equivalence classes, leave-copy-out / leave-set-out | WL57 KW01 |
| `estimate` | regions (unit, sample, region, num, den [, locus, control_depth]) | `UNIT_ESTIMATES.tsv` (dosage, 95 % interval with one region left out at a time, state, reading) | WL57 KW01 |
| `calibrate` | control word counts, NEG- word counts, architectures | sensitivity grid, dosage calibration, `CALIBRATION_RECORD.json` (your own run; KWeave ships no calibration) | WL57 KW02 |
| `passport` | identifiability summary, gate table, control plan [, calibration record] | library passport with release state | WL57 KW03 / KW07 |
| `evidence` | measurements (object_id, channel, sample, dosage, lo, hi, state, n_regions, n_words), channels | multi-marker evidence, combined status (named states, never averaged), dependency | WL58 A |
| `sufficiency` / `precision` | values (sample, object, value) + `--groups` with families | sampling sufficiency (random and family-balanced designs); cluster-robust precision, individuals needed, leave-families-out | WL58 B3.3 / W1 |
| `formula` / `cluster-report` | unit table (unit + layer columns), dosage (sample, unit, dosage) | formula result; self-contained HTML report of one cluster | WL58 W3 |
| `report` | any estimate table (nkmer `sample_copy_estimates.tsv` or your own) | the default report below | rule 11 |
| `relationships` | dosage (sample, unit, dosage, state), groups with two groups [, train, layers, gate] | containment with permutation null, profiles, composition, held-out classifier, leakage, leave-outs | WL59 |
| `depth-dosage` | depth (sample, setting, interval_id, depth), intervals | depth dosage per individual and MAPQ setting side by side; strict / permissive flag; SV lookup | WL04 K6 |
| `cohort-audit` | estimates (sample, setting, estimate) + `--primary` | agreement between settings (Spearman, Pearson, ICC(A,1) / ICC(C,1)), Bland-Altman against the primary, 1D mixtures k 1-3 with BIC, bootstrap membership, persistence over settings, NEG- / POS- calibration of the BIC choice | WL38 / L31 |
| `low-call` | targets + marker words + control words (or a cell table) | how often the low-call rule fires without a loss, and what each low call looks like (17.3) |
| `variable-copies` | targets + dosage (long or wide) [, families] | which copies and clusters differ most among the samples, beyond the single-copy controls, and do the differences follow families (17.4) |
| `word-catalogue`, `word-catalogue-page` | genomes, GFF3, gene table with groups | how many marker words each gene copy has, where in the gene, and how specific they are; figure page (17.5) |
| `class-state-page` | page spec: classes, copies, regions, members, cells; optional coverage table | figure page: which copies are low in which class of individuals, optional squares of two classifications (17.7) |
| `class-state-test` | copies, regions, members (class per region and individual), cells, families | P and q per copy and region: does the low state, or the share of found words, follow the class within families (17.8) |
| `copy-matrix-page` | cells (copy, individual, share found, dosage), copies, individuals | figure page of one cluster: every copy in every individual, low calls marked, map of the copies, share of words found (17.6) |
| `pav` | regions (unit, sample, region, num, den [, setting]) [, control words, NEG- words] | presence / absence states (supported presence / supported absence / ambiguous / insufficient markers); false-absence calibration on each sample's own control words (`--state-rule pav` or `kw01`) | WL38 / L31, L130 |
| `copy-words` | incidence (word, copy), counts (sample, word, count, expected) | per copy x individual: copy-specific and shared words apart, share found, dosage, FOUND / LOW_SIGNAL / NOT_FOUND / NOT_TESTABLE | WL73 |
| `array-controls` | word occurrences, context words, mask counts, marker counts (each optional) | C21 context separability, C22 off-locus mask, C23 mask check, C24 saturation; a control without its input is NOT_RUN | WL01 (k-mer side) |

### 17.1 What every summary over individuals writes by default

`estimate`, `report`, `cluster-report`, `relationships` and `depth-dosage` write beside their own tables:

| file | content |
|---|---|
| `LOCUS_TABLE.tsv` | per target: n individuals, n not assessed, n families, among-individual SD, among-family SD of family medians, control SD (single-copy; multi-copy for array targets, C20), spread / control SD, orthogonal check (`not declared` unless `--orthogonal`), dependency class, control depth range, unit, `copy_number_status` |
| `FAMILY_SUMMARY.tsv` | per target x family: n, median, min, max |
| `EVENTS_BY_FAMILY.tsv` | a low / absent state shared by sibs counts once per family (events) beside the individuals |
| `EVIDENCE_DEPENDENCY.tsv` | estimators of one read set are `shared reads (not independent)`; `--independent` declares another assay |
| `CONFOUNDERS_PER_INDIVIDUAL.tsv` / `CONFOUNDER_ASSOCIATION.tsv` | computed: control depth, GC bias of the library (`--control-depth-table`); declared: `--confounders`; association as Spearman rho or eta squared, no p value (a control variable is not a null model) |
| `ESTIMATES_RAW_AND_ADJUSTED.tsv` | raw estimate beside the estimate adjusted for the numeric confounders, and the family median |
| `DEPTH_COMMENTS.tsv` | per individual x target: normalisation named, raw and normalised value, control depth, cohort depth range, testability (control depth < `--min-control-depth` 5 and a value under 0.25 -> `NOT_TESTABLE`, never 0), expected precision at this depth, inside / outside the control spread, whether the value holds at the cohort's lowest depth (precision model: counting noise ~ 1 / sqrt(depth), not a downsampling) |

Headers state the sampling (`--sampling` key / value table with unit, n, selection_rule [, seed]; else `sampling not
declared`) and the confounders (`confounders not declared` when absent). `report --marker-counts` adds the C24
saturation table; `report --specific-level copy --shared-level cluster` writes copy-specific and shared-word dosage apart.

    python nkmer_cli.py measure estimate --regions regions.tsv --groups fish_families.tsv --control-estimates ctl.tsv --out est
    python nkmer_cli.py measure report --estimates run1/sample_copy_estimates.tsv --target-col group --groups fish_families.tsv --out rep

**`WARNING: too few random draws`** (standard error and table header): with this number of draws, permutations or single-copy controls no single test can pass, however strong its effect; "nothing significant" then does not show that there is no effect. Use the number of draws that the warning gives. With the defaults this starts above 25 low calls (`low-call --null-draws` 500) and above 100 copies (`variable-copies --permutations` 2000). For `q_excess` of `variable-copies` each single-copy control is one draw: more controls, not more permutations. **`the groups allow only N different arrangements`**: more draws do not help.

### 17.2 Worked examples (lane runs; parity cases, not shipped numbers)

- Copy-level states of three gene clusters (lane WL57 phase 1.3; one of them a TRIM cluster, one a C-type lectin
  cluster): the ported state rule gives the stored state of 4,470 of 4,470 cells and the stored region pattern of 1,928
  of 1,928 non-presence cells (COMPUTED, WL142 MS25 parity). Dosage and intervals were not recomputed (the lane's
  region counts were not read) {missing runtime dependency}.
- Two configuration groups of one TRIM cluster (lane WL59): `relationships` with `--two-groups` set to the group column;
  every number stays ESTIMATED until the gate table shows C11-C19 passed.
- Hierarchical word sets of an NLR cluster (lane L130, 30 fish x 13 word levels): the ported state rule gives the stored
  state of 8,850 of 8,850 cells (COMPUTED, WL142 MS25 parity). The word levels (copy-specific, OG-shared,
  family-shared, junction, block-confined) are target-table levels of `discover`; the family-level permutation of
  that lane is a ScanWeave analysis.
- A TRIM cluster across 16 read / mapping settings (lane WL38 / L31): `cohort-audit --primary <setting>` and `pav`;
  parity not run.

### 17.3 `low-call`: is a low call more than a technical miss? [EXPERIMENTAL]

A low call is a declared rule on one target in one sample: share of its marker words found under `--found-cut` (0.2) and mean
relative dosage under `--dosage-cut` (0.35). A word is found when its count is at least max(1, 0.1 x the count expected at its
GC number). The rule is separate from the `result_state` rule. **A low call is not a deletion**; no table assigns a mechanism.

    python nkmer_cli.py measure low-call --targets targets.tsv --words words.tsv --control-words control_words.tsv \
        --groups families.tsv --alternatives alternatives.tsv --out low

`targets.tsv`: `target`, `readable`, `single_copy_control`, and optionally `gc`, `contig`, `cluster`, `control_group` (id of a
multicopy group with a stable copy number). `words.tsv`: `target`, `region`, `gc`, then one count column per sample.
`control_words.tsv`: `gc`, then one count column per sample. Every layer whose input is given runs; the others are listed in
`LAYERS.tsv` as `NOT_RUN` with the missing input.

| Output | Question |
|---|---|
| `CELLS.tsv`, `LOW_CALLS.tsv` | state per target x sample; the two discordant quadrants keep their own state; one row per low call with all layers |
| `SAMPLE_QC.tsv` | are the single-copy controls recovered in this sample? `COVERAGE_PROBLEM`, `GC_RESIDUAL`, `LOW_BURDEN_OUTLIER` |
| `WORD_MISS.tsv` | how often is a present word missed? Mixture per sample: absent, on one haplotype, on both |
| `EXPECTED_LOW.tsv`, `EXPECTED_LOW_BY_REGIONS.tsv` | probability of a low call without a loss, by read sampling alone and by whole regions drawn from the controls |
| `THRESHOLD_REPORT.tsv` | both cuts swept over controls, pseudo-copies and real cells; a report, no pass rule |
| `LOW_CALLS.tsv` pattern columns, `REGION_PATTERN_CONTROLS.tsv` | did all words go down together, or only some regions? Planted NEG- / POS+ controls on your own counts |
| `LOW_CALLS.tsv` alternative columns | are words of a counterpart or other allele up in the same sample? |
| `LOW_CALLS.tsv` inheritance columns, `INHERITANCE_CONTROLS.tsv` | do full sibs share the call more than sibs drawn inside the pedigree block? NEG-: permuted families |
| `COLOWNESS.tsv` | are the low calls of a target in the same samples as those of targets on other sequences: `shared_pattern`, `sample_effect`, or `no_shared_sample_pattern_found` (nothing below P 0.05, uncorrected; not evidence for an effect of the locus) |
| `CONTROL_COPY_RATE.tsv`, `CLUSTERS.tsv`, `CLUSTER_COHORT_TEST.tsv`, `PSEUDO_CLUSTERS.tsv` | how many clusters would hold a variable copy without any loss? |

Read before use:
- **Region pattern.** When a planted control does not pass, `LAYERS.tsv` and the column `pattern_controls` say so; read the states
  as descriptive then. In the lane data 13 % of the proportional reductions had P <= 0.05 (nominal 5 %): the test is too liberal there.
- **Support.** `INSUFFICIENT_CALIBRATION_SUPPORT {reason}` is a result. Clusters of a size without at least five control groups
  have no calibrated expectation, however small their P value.
- **Families.** A sample without a declared family is a family of its own; undeclared samples are never pooled.
- **Not covered.** Read competition between near-identical copies and structural-variant evidence are not modelled here.

### 17.4 `variable-copies`: which copies differ most among the samples? [EXPERIMENTAL]

    python nkmer_cli.py measure variable-copies --targets targets.tsv --dosage dosage.tsv --wide --groups families.tsv --out variable

`targets.tsv`: `target`, `readable`, `single_copy_control`, `words` [, `cluster`; further columns are carried along]. At least 40 usable single-copy
controls. `families.tsv`: `sample`, `family` [, `block`]. Outputs: `COPIES_RANKED.tsv`, `CLUSTERS_RANKED.tsv`, `TWO_STATE_COPIES_BY_SAMPLE.tsv` (which sample is
low, intermediate or present), `CONTROL_BACKGROUND.tsv` (how often the controls show the same signs).

| Grade | Meaning |
|---|---|
| 1 | two states (rule below), and sibs resemble each other more than in 95 % of the controls |
| 2 | two states, families not shown |
| 3 | graded differences that follow families |
| 4 | spread above the controls only |
| 5 | no difference shown |

**Two states** needs three things: at least `--min-minor` samples low and as many present; spread beyond the controls (P_excess <= `--fdr`); and separate
dosage levels (none, one, two ... copies) that describe the samples better than one continuous distribution (BIC gain of 6 or more). `low_and_present` = the first
condition alone: a graded copy can have it. On planted data (80 draws each, 60 samples) continuous noise of seven shapes passed in at most 1.3 %; true copy states passed in
94 to 100 % when the scatter of one copy was 0.10, and in 40 % when it was 0.15. **A noisy copy with real states can be missed.**

**Families.** With a column `block` the labels are permuted inside the blocks and the grade uses that P. The controls can follow families too, so the share of variance
must also exceed the 95 % limit of the controls. The controls lie near dosage 1: that none of them has two states shows little about copies with a lower dosage.

A difference counts only when at least `--min-minor` samples carry it. **Low = the copy's own words are rare in that sample: a missing copy or a diverged one,
not decided here.** Families sequenced as batches would look like inheritance. A two-state copy can be scored; it says nothing about a trait.

### 17.5 `word-catalogue`: which words mark which gene copy? [EXPERIMENTAL]

    python nkmer_cli.py measure word-catalogue --genome A=a.fa --genome B=b.fa --gff A=a.gff3 --gff B=b.gff3 --genes genes.tsv \
        --levels ancestral_group,cluster,family --out words
    python nkmer_cli.py measure word-catalogue-page --catalogue words --out page

`genes.tsv`: `genome`, `gene` (ID in the GFF3), `set`, the group columns [, `copy_id`, `transcript`]. Rows with a set are reported. **List every member of every
group, also those without a set:** a word shared with an unlisted member counts as not specific.
A gene without a value in a group column is a group of its own.

- **Level of a word** = the finest group that holds every place where the word occurs in the genomes given: one copy, then your groups, else not specific.
  Where two **reported** genes overlap, a shared word is not `one copy`. An overlapping gene without a set does not change the level of a
  genomic word; it still cuts the upstream region, and its transcripts still count for junction words. A word gets one level in the summary, the finest one it has in any gene.
- **Places:** coding exon, untranslated exon, splice donor and acceptor (word crosses the exon end), intron, upstream (`--upstream`, cut at the next gene), and
  exon-exon junction. A junction word exists in RNA only; found in a genome it is not specific. It is looked for in every annotated spliced transcript,
  and its genome columns count genes whose transcripts carry it.
- **Sample.** `--sample 16` counts one word in 16 for the long places (introns, upstream) and marks these numbers ESTIMATED with a 95 % interval; places under
  `--exact-places` stay exact. A word is in the sample or not wherever it occurs, so its level is exact.
  From the sample, an intron tells a copy apart with at least 2 sampled copy-specific words: a gene that differs in 31 intron words passes in about 6 of 10 cases at 1 in 16.
- **Outputs:** `WORDS_BY_PLACE.tsv`, `COPIES.tsv` (what tells each copy apart: at least `--min-words` words, default k, because one changed base changes up to k words;
  `no readable sequence` = only N or shorter than one word, `no gene model`: both not assessed, their word columns are empty),
  `PROFILE.tsv`, `MAP.tsv` (with `--map COLUMN=VALUE`), `CHECKS.tsv`, `CATALOGUE.json`, and `MARKER_WORDS.tsv.gz` with `--write-words` (large; it gets this name only when complete). `--out` must not hold an earlier run.
- **Page:** panels A to E from these tables; every number drawn is in `<out>_VALUES.tsv`.

**Copy-specific means unique in the genomes given.** Other individuals are not tested: check a marker in more animals before use.

### 17.6 `copy-matrix-page`: every copy of one cluster in every individual [EXPERIMENTAL]

    python nkmer_cli.py measure copy-matrix-page --cells cells.tsv --copies copies.tsv --individuals individuals.tsv \
        --track "intact=gene model intact" --kinds "no reads,unique reads,intermediate depth" --min-words 100 --out page

One page shows one cluster on one contig (up to 60 copies and 150 individuals). It draws given values; it measures nothing.

- `cells.tsv`: copy_id, individual, share_found (0 to 1), dosage; optional `state` and `kind`.
  `copy-words` gives the numbers but not this form: it writes one row per word class with `copy`, `sample` and states of its own.
  Take the rows of the copy-specific words, rename `copy` and `sample`, and leave its state column out.
- `copies.tsv`: copy_id, contig, start0, end (0-based half-open); optional label, readable (yes / no), words, columns for `--track`.
- `individuals.tsv`: individual; optional label, family, group, mark (yes / no), control_share. Families are kept together.

State of a cell without a given one: found (share >= `--min-found`), low (share below it and dosage < `--low-dosage`), unclear
(share below it, dosage not low), unreadable (the copy has too few words), not measured (no row, no share, or a share below
the limit without a dosage). A cell that is not measured is left open and is never written as 0; an individual or a copy
without a measured cell gets no count and stands in no denominator. Low means missing or diverged: the page cannot tell which. Dosage is not
copy number. Outputs: png, pdf, `_VALUES.tsv` (every printed number), `_CELLS.tsv` (every drawn cell with state and colour), `_AUDIT.tsv` (what was left out).

### 17.7 `class-state-page`: which copies are low in which class of individuals [EXPERIMENTAL]

    python nkmer_cli.py measure class-state-page --spec page.json --out page

The fields of the spec stand at the top of `kweave_measure/ports_classstate.py`. A class is declared per region and individual,
for example the karyotype of an inversion; the page never infers it.

- States: one row per copy, one square per individual, grouped by its class in the region of the copy. The state follows the rule
  of 17.6 (`min_found`, `low_dosage`) or the given column `state`. `n` counts the individuals with a measured cell (found, low, unclear);
  a cell that is not measured is an open square and is not in `n`. An individual without a class in the region is left out and counted in the message.
- The sentence counts in which class each copy is low most often. A tie counts for no class; a copy without a measured individual in some class is not judged. It is a description, not a test.
- `q` is given, never computed here: `class-state-test` (17.8) computes it. Individuals of one family are not independent, so a test must permute inside families.
- Coverage (optional): one square per unit, rows and columns are two classifications of the units. Every row and column pair must be in the table; 0 is written as 0. An empty `part`, `whole` or `sum` is printed as a dash. One row can be marked.
- What is given but not drawn (copies outside the region, regions or clusters without a listed copy, cells of unknown copies) is told in the message.
- Outputs: png, pdf, `_VALUES.tsv`, `_CELLS.tsv` (every square), `_CLASSES.tsv` (low, measured, not measured per copy and class), `_AUDIT.tsv` (what was left out). A coverage row with one empty value has no total.

Compared with Extended Data Fig. 3 of MS2B (COMPUTED, 29 Dec 2026): 840 of 840 states, 42 of 42 class counts, 14 of 14 q values,
89 of 89 copy positions and 42 of 42 numbers of the coverage panel are equal. Independent check 29 Dec 2026: 1,027 values confirmed; faults on other inputs corrected.

### 17.8 `class-state-test`: does a copy follow the class of the individuals in its region? [EXPERIMENTAL]

    python nkmer_cli.py measure class-state-test --copies copies.tsv --regions regions.tsv --members members.tsv --cells cells.tsv --families families.tsv --out test

Example: is a gene copy inside an inversion low in the individuals that carry the inverted arrangement? Works for any region and any class that can be written as a number (`--scores standard=0,mixed=1,inverted=2` for words).

- Three values per copy: `low` (the state of 17.6) and `share` (share of found words minus the median of all readable copies of the region in the same individual), `share_alone` (the share itself).
- Classes are permuted inside full-sib families only. A copy that is low in one whole family and nowhere else is not tested.
- One Benjamini-Hochberg correction over all copies and all regions, for each value.
- A cell that was not measured is left out for that copy, never counted as found. Individuals without a class, a family or a cell are left out and counted in `REGIONS.tsv`, and so are copies that cross the border of a region. Words such as NA or unknown are refused as names; leave the cell empty.
- `share` reacts to every sequence difference between the classes. Single-copy genes of the same regions react too, so read `GROUPS.tsv` before saying anything about gene copies.
  It also reacts to the other copies: when many copies of a region follow the class, the median moves and an unchanged copy gets a small P (in a simulation 46% of the unchanged copies when 4 of 11 followed the class, ESTIMATED).
  `share_alone` is the same share without the median. Do not name a single copy from `P_share` alone.
- `informative = no`: the low state varies only in families with one class. P is 1, and the copy still counts in the correction.
- `same_low_set`: copies of the region that are low in exactly the same individuals. They may be one event.
- Outputs: `TESTS.tsv`, `REGIONS.tsv`, `GROUPS.tsv`, run record.

Compared with the lane table behind Extended Data Fig. 3 of MS2B (COMPUTED, 29 Dec 2026; 1,743 copies in 41 inversions, 60 individuals of 16 families): with the random numbers of the lane 256 of 256 P and q of the low state are equal,
and the same 28 copies have q < 0.05. Of the 1,743 P of the share, 1,741 are equal and two differ by 0.0001 {execution version: the lane rounds the shares to 32 bits}. With its own random numbers the command finds the same 28 copies.
An independent recount with 99,999 permutations finds the same 28; the largest difference of a P is 0.015 {random draws}. In the share test 24 of 56 single-copy genes (43%) have q < 0.05, as many as the copies of gene clusters (43%):
that value does not single out gene copies. In the low test no single-copy gene could be tested, so it has no such background.
Independent check 29 Dec 2026: all counts and states of 1,743 copies and the 28 copies confirmed by a second program; ten faults on other inputs corrected with regression tests. In simulations without an effect the low test gave P <= 0.05 in at most 2.6% of the tests (ESTIMATED).
