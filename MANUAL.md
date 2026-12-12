# KWeave manual

For `nkmer` 0.4.0 and `aamultik` on the branch `review-2026-12-08` (8 Dec 2026). Rules: `SPEC.md`. Files and columns:
`INTERFACE.md`.

## 1. Requirements

Python 3.11 with numpy, pandas, scipy (result states), pytest (tests); matplotlib only for pilot figures. No external
k-mer counter. CRAM input needs `samtools` (the lane runs it under WSL); FASTQ and BAM need nothing else. Nothing is
installed: run the scripts from their folder.

```text
lanes/L09_nucleotide_kmer_engine/code/     nkmer_cli.py   + package nkmer/
lanes/L07_multik_protein_matcher/code/     multik.py, oto.py + packages aamultik/, otosynteny/
```

Memory: the engine holds the word union and one count array per policy in memory. Before a run on a 16-GB machine,
check that more than 1.2 GB is free; run one process at a time.

## 2. First run (no data needed)

```text
cd lanes/L09_nucleotide_kmer_engine/code
python -B nkmer_cli.py                self-test on the synthetic fixture: discover -> count -> dosage -> PASS / FAIL
python -B nkmer_cli.py settings       every default and where it comes from
python -B nkmer_cli.py control-matrix the 19 controls of a production call

cd lanes/L07_multik_protein_matcher/code
python -B multik.py                   self-test on the synthetic fixture
python -B oto.py                      self-test on the planted fixture
```

## 3. Marker discovery and dosage from reads

Write a target table (`target_definitions/TARGET_TABLE_TEMPLATE.tsv`): one row per copy, intervals 0-based half-open,
level columns coarse to fine, control targets of class `SINGLE_COPY`, NEG- targets of class `NEGATIVE`.

```text
python -B nkmer_cli.py discover --targets targets.tsv --reference ref.fa --out out/
python -B nkmer_cli.py dosage   --targets targets.tsv --reference ref.fa --out out/ \
        --reads FISH1=FISH1_R1.fq.gz,FISH1_R2.fq.gz --reads FISH2=... \
        --pedigree fish_table.tsv
```

`--reference`, `--exclude-bed`, `--exclude-fasta`, `--cache-dir`, `--k`, `--out` are resolved by the tool (argument,
then environment, then `nkmer_paths.json`); each resolved value is printed. `--targets` and `--reads` / `--bam` cannot
be guessed.

What `dosage` writes:

| Files | Since |
|---|---|
| catalogue tables, `sample_copy_estimates.tsv`, `marker_counts.tsv`, `control_depth.tsv`, `mixture_components.tsv` | 0.3.0, unchanged |
| `RESULT_STATE_*.tsv`, `CC_REPORT_flagged_fish_x_target.tsv`, `FOLLOWUP_trigger_table.tsv`, `FOLLOWUP_not_followed.tsv`, `RESULT_REPORT_parameters.json` | 0.4.0, default |
| `export/` (long TSV, matrices, VCF, annotation, covariates, `.fam`, group summary, fixed differences, set files) | 0.4.0, default |

`--no-states` gives the 0.3.0 outputs only. Optional: `--pedigree` (fish table), `--annotation` (feature annotation;
default: built from the target table), `--depth`, `--junction`.

Note on NEG- words: the result state needs NEG- words (targets of class `NEGATIVE`) to set the floor of each fish.
A panel without them gives `NOT_TESTABLE` with the flag `NEG_FLOOR_NOT_BELOW_LOW_CUT` on every row. Note on small
panels: the defaults ask for >= 100 testable words and an expected count of >= 30 for one unit; a small group is
`NOT_TESTABLE` with the flag that names the check.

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

The follow-up is part of `report.result_report` and runs when its inputs exist. It needs the counting pass:

```python
from nkmer import followup as FU
plan = FU.followup_plan(targets_spans, "ref.fa", FU.reference_counter("ref.fa"))    # BEFORE the pass: tiling words + regions to keep
# counting pass: add plan["words"].kmer_int to the word union; keep the records of plan["regions"] (+ unplaced reads)
out = report.result_report(metrics, pedigree=ped, followup=dict(plan=plan, tile_counts={fish: counts}, records={fish: records},
                                                                 control_depth={fish: depth}, reference="ref.fa"))
```

`targets_spans`: `target`, `contig`, `start0`, `end` (one row per assembled copy or interval). Records are tuples
`(flag, ref, pos0, mapq, cigar, seq, qual, name)` as the engine readers give them. Read `FOLLOWUP_not_followed.tsv`
first: it says for every row in a trigger state whether it was followed, in part, or not, and why. Then
`FOLLOWUP_not_covered_intervals.tsv` (`at_target`, `interval_state`, tested-tile density, chance columns) and
`FOLLOWUP_junction_rows.tsv`.

Limits to keep in mind when reading intervals: no breakpoint is known to the base unless a junction is placed; a tile
not covered in the comparison fish says nothing; at a flank word mean under 3, intervals under 10 kb are
`NOT_DECIDABLE_AT_DEPTH`; the chance check carries no information at a flank not-covered share under about 0.10; one
junction is one site, so at a control depth near 6 a fish that carries the junction on one haplotype can miss the
criterion by sampling.

## 6. Exports for GWAS, QTL and breeding analyses

```text
python -B nkmer_cli.py export --states out/RESULT_STATE_per_fish_x_target.tsv [--estimates out/sample_copy_estimates.tsv] \
        [--annotation features.tsv] [--pedigree <BroodLink exports/covariates.tsv>] [--reference ref.fa] [--min-fish 3] [--dosage-ranges] \
        [--gate gate_table.tsv] [--gate-rule withhold_failed|flag|withhold_not_pass] \
        [--policy P] [--estimator E] [--control-set C] [--assembly-version v1.0.2] \
        [--run-id R] [--count-store-md5 M] [--panel-md5 P] [--pedigree-fish-column fish_id] [--out out/export]
```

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

Do not: read `VAL` as a genotype dosage between 0 and 2; replace `NA` by 0; treat `fixed_differences.tsv` as a
population statement (it is "no tested fish of this table contradicts it", with n per group in the row); use a value
whose `quality` is not `PASS` without saying so.

ArchWeave targets (CR-87-4): the ArchWeave target table has the `nkmer` target schema, so `nkmer_cli.py discover
--targets <ArchWeave targets.tsv>` and `nkmer_cli.py dosage --targets <ArchWeave targets.tsv> --reads|--bam ...` count
it. Not run yet. There is no estimator for a unit array from its units and junctions (CR-87-7): array cells are
NOT_ASSESSED until one is defined.

## 7. Gate controls C11-C19 from stored counts

`nkmer/gate_controls.py` gives the cell values; `gate.ControlLedger` and `gate.gate_table` give the verdict.
`pilot/wl70_gate_c11_c19.py` is the driver that was used on the stored cohort counts (it holds the lane's paths; copy and
edit the path block for another run). C11 passes with the two MAPQ columns of k-mer rows (SPEC section 4).

## 8. `aamultik`

```text
python -B multik.py profile   --fasta proteins.faa --pairs pairs.tsv --out out/
python -B multik.py calibrate --fasta proteins.faa --reference-pairs reference_pairs.tsv --out ref/
python -B multik.py rank      --fasta proteins.faa --candidates candidates.tsv --reference ref/ --out out/
python -B multik.py sixframe  --queries queries.faa --dna windows.fa --out out/
python -B multik.py settings
```

A run whose inputs come from the fixture is marked `input_kind = fixture` in its manifest.

## 9. Tests

```text
python -B tests/run_package_tests.py L09s     nkmer 0.4.0 files, one pytest process per file (each under 5 min)
python -B tests/run_package_tests.py L07      aamultik
cd lanes/L09_nucleotide_kmer_engine/code && python -B -m pytest tests/test_export.py -q -p no:cacheprovider
```

The runner skips a command when free memory is under 1.2 GB (`--min-free-mb`). Results: `docs/TEST_RESULTS_<date>.tsv`.

## 10. Troubleshooting

| What you see | Cause | What to do |
|---|---|---|
| every row `NOT_TESTABLE`, flag `NEG_FLOOR_NOT_BELOW_LOW_CUT` | no NEG- words in the panel | add targets of class `NEGATIVE` |
| `FEWER_THAN_100_TESTABLE_WORDS` | small group | report at a coarser level, or pass `Params(min_words=...)` and state it |
| `FOLLOWUP_not_followed.tsv`: "{missing runtime dependency}" | the report was given no tiling counts / records | run the pass with `followup_plan` (section 5) |
| "class-level note, no default follow-up" | the target is in a trigger state in at least half of the fish | read `RESULT_STATE_class_notes_per_target.tsv`; `max_flagged_share=None` forces the follow-up |
| `vcf_not_exported.tsv` lists a feature | no coordinates, or members on several contigs | give `--annotation` with an interval; the feature is in the long table |
| `PanelReferenceError` / `ReferenceMismatchError` | panel and reference sha256 differ | rebuild the panel on that reference (`nkmer_cli.py rebuild`) |
| `ValueError: ... rows in a missing state carry a value` | an edited table breaks the export rule | restore `NA` for the missing states |

## 11. Citing

`CITATION.cff` (published snapshot 0.1.1-pre, DOI 10.5281/zenodo.24764871). The branch `review-2026-12-08` is not
released.

## 12. Maturity labels

```text
python -B nkmer_cli.py maturity [--out table.tsv] [--markdown]
```

Every step, export and command has one label: `[TESTED]`, `[EXPERIMENTAL]` or `[METHOD NOT YET CORRECT]` (table:
`SPEC.md` section 12, `docs/MATURITY.tsv`). Each command prints its label when it starts. Read the `maturity` field of
`EXPORT_MANIFEST.json` and `RESULT_REPORT_parameters.json` before using a file: the long table, the matrices, the
annotation and the covariates are `[TESTED]`; the VCF and the set files are `[EXPERIMENTAL]` (not yet read by an
independent parser); the interval rule, the chance check and the depth guard of the follow-up are `[EXPERIMENTAL]`
(chosen constants; the chance check gives no information at cohort depth). One step is `[METHOD NOT YET CORRECT]`:
region-first extraction as the read source of a dosage (`cram-plan --regions-bed` warns); use full decode for dosage.
