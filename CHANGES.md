# CHANGES: KWeave

Entries up to 2026-12-01 = one sync from the WL12 lanes each (`tools/sync_from_lanes.py`; file-by-file provenance with
sha256: `SYNC_MANIFEST.tsv`; code copied unchanged). Since the branch `review-2026-12-08` the files listed in `REPO_ONLY`
of the sync tool are written in this repository; every other file under `lanes/` is still a lane copy.

## 2026-12-12: branch `fix/verify-2026-12-12` (not released, not pushed): nkmer 0.4.1

Fix round of the verify-defeat pass of 12 Dec 2026 on 7ef3b67 (defects D1-D12, change requests CR-ALL-1..8,
CR-87-1..10). Regression tests: `tests/test_export_fix_2026_12_12.py` (cases K1-K11 of the verifier), `tests/test_membership.py`.

Fixed:
- D1 / CR-87-5: two policies / estimators / control sets for one fish x feature are refused BEFORE any de-duplication,
  unless the caller names the combination (`selection=`, CLI `--policy` / `--estimator` / `--control-set`) or the input
  marks exactly one combination per cell `export_default = yes`; the combination is in `estimator` and the provenance.
- D2 / CR-87-10 / CR-ALL-6: VCF FORMAT `GT:VAL:UB:ST:EST:FT` (`GT` = `./.`, dosage in `VAL`); no `DS`.
- D11: no VCF with 0 records; the manifest says why (`files_not_written`).
- D3: `copy_sum` over fewer copies than the group has -> `ESTIMATED_SUBSET_OF_COPIES` (dosage.py); in the export a
  subset / partial sum / copy_sum without coverage columns is `NOT_TESTABLE` with the covered share; `n_copies_covered`,
  `n_copies_reference`, `note` columns.
- D4 / D7 / CR-87-1 / CR-ALL-5: feature-id collisions refused; copy feature `copy:<Hap>:<gene id>`, panel id in
  `native_id`; new `feature_crosswalk.tsv`.
- D5: the export reads the control gate (`gate=`, `--gate`): `call_gate` column, header line, manifest summary
  (allow-listed NOT_TESTED controls such as C13 named); rule `withhold_failed` (default) / `flag` / `withhold_not_pass`;
  a value without a gate is `GATE_NOT_RUN`, never `PASS`.
- D6 / CR-ALL-1 / -7 / -8: every TSV export starts with `#weave-provenance: {json}` (tool, version, assembly, version,
  frame, inputs with md5, parameters), `# coordinates: 0-based half-open`, `# maturity: ...`; the CLI passes the
  assembly version (`--assembly-version`, else `nkmer_paths.json`).
- D8: a file takes the lowest label of what it holds (policies, input steps, BroodLink family / CC); new keys
  `step:pedigree_family_cc_broodlink` [METHOD NOT YET CORRECT], `step:dosage_policy_not_in_maturity_map`
  [EXPERIMENTAL], `export:crosswalk`; `maturity.POLICY_MATURITY`, `maturity.file_label`.
- D9: explicit state maps (`export.STATE_MAP`, `export.ESTIMATE_STATUS_MAP`); an unknown word stops the export.
- D10 / CR-87-3: `nkmer_paths.json` default reference = fClaHyb v1.0.2 combined FASTA with the sha256 of its
  `SHA256SUMS.txt`; `assembly`, `assembly_version`, `frame` keys.
- D12: a fish listed twice in the pedigree with different attributes is refused.
- CR-ALL-3: `state` = contract state; the KWeave word moves to `tool_state`.
- CR-ALL-2 / CR-87-2 / CR-87-6: fish columns `family`, `cc` (read by BroodLink names, source md5 in the provenance);
  annotation / set link column `gene_family`.
- MRB063: `nkmer.membership.load_family_membership` (registered id-keyed membership table only); the three cohort pilots
  that group families by description label carry a header and a run-time warning (no logic, no number changed).
- aamultik: the two tests that need the real regression fixture (excluded from the repository by
  `tools/sync_from_lanes.py`) skip with that reason; slow tests behind the opt-in marker (see `docs`/hand-back).

Breaks against 0.4.0 (exports only; counting, panels, result states and stored outputs are unchanged):
- `dosage_long.tsv`: `state` holds the contract state (0.4.0: the KWeave word, now in `tool_state`); new columns
  `tool_state`, `call_gate`, `n_copies_covered`, `n_copies_reference`, `note`, `control_set`; column order changed;
  `quality` can be `GATE_NOT_RUN` / `GATE_FAIL` / `FLAGGED;GATE_NOT_RUN`; `estimator` carries `|policy=` / `|control_set=`.
- Copy feature ids `copy:<panel id>` -> `copy:<Hap>:<gene id>`.
- VCF FORMAT `DS:UB:ST:EST:FT` -> `GT:VAL:UB:ST:EST:FT`; no VCF without coordinates.
- Every TSV export starts with three `#` lines (read with `comment="#"`).
- Column aliases kept for ONE version (removed in the next one): `covariates.tsv` `broodstock_family` (= `family`),
  `network_component` (= `cc`). Renamed without alias: `group_type` values `broodstock_family` / `network_component` ->
  `family` / `cc`; annotation and set column `family` (gene family) -> `gene_family` (the input annotation's `family`
  is still read as `gene_family`).
- Unknown state words and duplicate pedigree fish now stop the export instead of passing.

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
