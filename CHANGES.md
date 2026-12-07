# CHANGES: KWeave

Entries up to 2026-12-01 = one sync from the WL12 lanes each (`tools/sync_from_lanes.py`; file-by-file provenance with
sha256: `SYNC_MANIFEST.tsv`; code copied unchanged). Since the branch `review-2026-12-08` the files listed in `REPO_ONLY`
of the sync tool are written in this repository; every other file under `lanes/` is still a lane copy.

## 2026-12-08: branch `review-2026-12-08` (not released, not pushed): nkmer 0.4.0

Sync: L09 lane state of 8 Dec (`pilot/fc07f_panel_extension.py`, `tests/test_fc07f_extra_panels.py`, edits of three
pilots and `tests/mapq_fixture.py`, receipt `RECEIPT_nkmer_extra_panels_2026-12-01.md`).

New, default behaviour:
- **Result state** per fish x target (`nkmer/result_state.py`): `DOSAGE_ESTIMATED`, `LOW_RELATIVE_TO_COHORT`,
  `LOW_SIGNAL`, `NOT_FOUND`, `NOT_FOUND_JUNCTION_SUPPORTED`, `NOT_TESTABLE`; class-level note for word classes that are
  low in the whole cohort; `metrics_from_catalogue` for the `discover` -> `dosage` path.
- **Default follow-up** of `NOT_FOUND` / `LOW_SIGNAL` rows (`nkmer/followup.py`): flank tiling profile, runs, intervals
  (3-tile cap, 10-kb no-decision limit, chance check, depth guard), junction words; trigger only for targets in a
  trigger state in fewer than half of the fish.
- **CC-aware report** (family and pedigree-component sharing of every flagged row) and `nkmer/report.py`
  (`result_report`, `write_report`).
- **Exports** for GWAS / QTL / breeding analyses (`nkmer/export.py`): long TSV, matrices, VCF, feature annotation,
  covariates, `.fam`, group summary, fixed differences, set files. Missing states are missing with the reason, never 0.
- **Gate controls C11-C19** from stored counts (`nkmer/gate_controls.py`, pilots `wl70_gate_c11_c19.py`,
  `c19_f1_longread_pass.py`, `wl70_md5_inventory.py`). C11 is a run with the two MAPQ columns (all records, MAPQ >= 20)
  of k-mer rows (author decision WL70-Q2-C11-third-column, 8 Dec 2026).
- **Maturity labels** (`nkmer/maturity.py`, `docs/MATURITY.tsv`): one of `[TESTED]`, `[EXPERIMENTAL]`,
  `[METHOD NOT YET CORRECT]` per step, export, report table and command; `maturity` field in the export manifest and the
  report parameters; run-time warning for `[METHOD NOT YET CORRECT]`.
- CLI: `states`, `export`, `maturity`; `dosage` options `--no-states`, `--pedigree`, `--annotation`, `--depth`, `--junction`.
- Docs: `SPEC.md`, `MANUAL.md`, `INTERFACE.md`, `docs/REVIEW_2026-12-08.md`, PDF exports in `docs/`.

Compatibility:
- Unchanged: every 0.3.0 output file of `discover` / `dosage`; public names of `nkmer`; `ENGINE_VERSION`
  (`nkmer 0.3.0 (F-C07b, 2026-11-30)`, written into count caches and panel manifests: stored counts and panels stay valid).
- Break 1: `dosage` writes `RESULT_STATE_*`, `CC_REPORT_*`, `FOLLOWUP_*`, `RESULT_REPORT_parameters.json` and `export/`
  by default. `--no-states` gives the 0.3.0 output set.
- Break 2 (against the development tables of 7 Dec, not against a release): `LOW_SIGNAL` is split; rows of a word class
  whose cohort median is under 0.25 unit are `DOSAGE_ESTIMATED` with the flag `CLASS_COHORT_MEDIAN_BELOW_LOW_CUT`.
  `result_state.Params(legacy_low_labels=True)` gives the labels of 7 Dec.
- Break 3 (same): `followup.default_followup` applies the cohort-wide trigger rule (`max_flagged_share=None` = every
  row in a trigger state) and returns the extra table `triggers`.
- Break 4 (same): C11 two-column rule; `gate_controls.mapq_status(required=MAPQ_COLUMNS)` gives the three-column rule.
- `tools/sync_from_lanes.py`: files in `REPO_ONLY` are never removed or overwritten by a sync.
- `tests/run_package_tests.py`: new row `L09s`; default memory floor 1,200 MB (was 300), with a wait of up to
  `--wait-s` seconds (default 900) before a command is skipped.

Tests: `docs/TEST_RESULTS_2026-12-08.tsv`.

## 2026-12-01: initial snapshot

- Packages: `nkmer` 0.3.0 (L09, with `pilot/` and `target_definitions/`), `aamultik` (L07, with `otosynteny/`).
- Left out: L07 `fixture/real_1to1_regression.faa` and `real_1to1_regression_pairs.tsv` (protein sequences of the
  unpublished assemblies), caches, RESULTS.
- `docs/dev_evidence/`: 10 small evidence files (receipts, L07 control tables) + `INDEX.md`; L09 cohort reports not copied.
- Tests run from this copy: `docs/TEST_RESULTS_2026-12-01.tsv`.
