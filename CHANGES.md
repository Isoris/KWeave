# CHANGES: KWeave

## 31 Dec 2026: P values that could be 0 (bug fix)

- `relationships`: `RELATIONSHIPS_containment.tsv` has a new column `P` = (1 + permutations at least as large) / (permutations + 1). `share_null_ge_observed` stays a share and can be 0; it is not a P value.
- family bootstrap in `w11.py` (no command uses it): (1 + count) / (draws + 1) instead of count / draws.

## 31 Dec 2026: warning when the random draws are too few

- `measure low-call`, `variable-copies`, `class-state-test`, `relationships`, `cohort-audit`: a P from random draws cannot be smaller than 1 / (draws + 1). When this smallest P is too large for one test alone
  to pass, after the correction where there is one, a warning is printed on standard error and stands in the header of every table of the run, with the number of draws that is enough. It also warns when the
  groups allow too few different arrangements; more draws do not help then. No P, q, state or default changes. The rule is in `kweave_measure/drawcheck.py`, the same file in every tool.

## 30 Dec 2026: low calls without a shared sample pattern are no longer called a locus effect (label)

- `COLOWNESS.tsv`, column `locus_or_sample`: `locus_effect` is now `no_shared_sample_pattern_found`. The state means that neither test is below 0.05; random low calls got it in 93 % of the targets.
  The numbers in the table do not change.

## 30 Dec 2026: a region without an expected count is left out above the line too (bug fix)

- `estimate`, `calibrate`: observed words of a region whose expected count is 0 were added to the dosage while nothing was added below the line, so the dosage was too high. They are left out now,
  as `pav` and the interval already did. Two stored tables with 1,291 and 5,812 regions in 30 fish hold no such region: no stored number there changes. Test: `test_interval_left_out.py`.

## 30 Dec 2026: interval of the word dosage corrected (METHOD CHANGE, approved by the author)

- `estimate`, `calibrate`, `pav`: the 95 % interval is made by leaving out one region at a time, with t limits (regions - 1), lower limit not below 0. Before: regions resampled, which held the
  true dosage in 72 % (3 regions), 82 % (5), 89 % (10), 92 % (20) of planted units; now 94 to 95 %. The dosage does not change. States do: a unit whose interval reaches the cut becomes `ambiguous`.
  Half dosage on 3 regions is found in 50 % (before 97 %), on 5 regions in 93 %, from 8 regions in all.
- `--interval resample` gives the earlier interval, to reproduce stored tables.

Entries up to 2026-12-01 = one sync from the WL12 lanes each (`tools/sync_from_lanes.py`; file-by-file provenance with
sha256: `SYNC_MANIFEST.tsv`; code copied unchanged). Since the branch `review-2026-12-08` the files listed in `REPO_ONLY`
of the sync tool are written in this repository; every other file under `lanes/` is still a lane copy.

## 2026-12-28: branch `feat/wl142-ports2-2026-12-28` (not released, not pushed)

Equal values no longer decided by the order of the rows (30 Dec 2026): the clip sequence named at a breakpoint (equal counts: smallest sequence) and the most variable copy of a
cluster (equal values: smallest id). Counts, positions and states are not concerned.

`measure low-call` (MANUAL 17.3): port of the WL174 calibration steps marked MEASURED (A1, A3 to A5, A7, A8, B1, B1b, B2, B2c, C3 to C5).
- 30 Dec 2026: `followup`: a covered share of 0 inside a not-covered interval no longer stops with a division by zero; it gives the strict runs. Other values unchanged.
- Changed against the lane: the word-miss mixture is fitted from two starts and the better fit is kept (the lane start alone can
  stop at a fit without a one-haplotype class; `mix_loglik_gain_over_first_start`); planted controls of the region pattern run by
  default with a pass rule; a sample without a declared family is its own family; missing cells have the state NOT_ASSESSED.
- `measure word-catalogue` and `word-catalogue-page` (MANUAL 17.5): port of the marker-word catalogue of paper MS2B (Extended Data Fig. 9) for any genomes and groups.
  Changed against the lane: junction words are looked for in whole spliced transcripts, not only around each pair of exons; one level per word also where genes overlap.
  A gene that overlaps a reported gene takes the level `one copy` away only when it is reported too (as in the lane).
  With one level per word the coarser levels move: in the clusters of MS2B one ancestral group +2.7 % and one cluster -5.8 % of the coding words, one orthogroup -25 % of the intron words; one copy is unchanged.
  Genes with only N are `no readable sequence`, not `not distinguishable`. The row `all features` of the lane is not written. Independent check 29 Dec 2026: faults corrected.
- `measure copy-matrix-page` (MANUAL 17.6): port of the copy x individual page of paper MS2B (Extended Data Fig. 1) for any cluster. States come from two stated limits or from the table; not measured is its own state.
  Independent check (29 Dec 2026): 1,740 cells and all printed numbers of the real page confirmed. Corrected for other inputs: an individual or copy without a measured cell has no count
  (it was 0), quotes in ids, `$` in names, 60 copies and 150 small families fit, rows that start with # are refused (also in `low-call` and `word-catalogue`).
- Both pages write `<out>_AUDIT.tsv` (what was left out or is empty). Second check of 29 Dec 2026 (numbers of both real pages confirmed again), then corrected: a readable copy without a measured cell stands in no denominator of `copy-matrix-page`;
  a row of the coverage panel with one empty value has no total (the empty value counted as 0) in `class-state-page`.
- `measure class-state-test` (MANUAL 17.8): port of the karyotype test behind the same figure (lane WL155, `fam2.py`), for any regions, classes and families. 256 of 256 P and q equal. New against the lane: states for what was not tested, missing cells left out per copy,
  result independent of the other copies and of the row order, summary by group, copies that are low in the same individuals.
  Independent check of the same day: real numbers confirmed. Corrected, with four regression tests: words for missing values refused as names, ties on any scale of the classes, no old table left in the folder, a share that never varies is not tested,
  copies over a border and individuals without a cell counted. New: `share_alone`, because the region median can give an unchanged copy a small `P_share`.
- `measure class-state-page` (MANUAL 17.7): port of the page of low copies by inversion karyotype of paper MS2B (Extended Data Fig. 3) for any declared classes and regions; the rule of the states is shared with `copy-matrix-page`.
  Independent check (29 Dec 2026): 1,027 values of the real page confirmed. Corrected for other inputs: limits that are no number, empty counts shown as 0, squares under the next column,
  classes without a measured individual in the reading sentence, `no` read as yes, equal or white class colours, wrong form of the spec; what is not drawn is told.
- `measure variable-copies` (MANUAL 17.4), new method, not a port: rank of copies and clusters by the variation of their dosage among samples.
  Corrected after the independent check (28 Dec 2026): two states need separate dosage levels, not only low and high samples; the family grade uses the P inside
  the declared blocks and must exceed the controls; controls and targets are scaled alike; a missing copy gives no cluster sum for that sample; `1.0` is read as yes,
  other text is refused; a `#` inside a field no longer cuts the row (also `low-call`); a column twice is refused.
- Not ported: structural-variant evidence (B3), simulation of paralogue read competition (C1), mechanism assignment (CopyWeave).

## 2026-12-18: branch `feat/wl142-ports-2026-12-18` (from `feat/wl142-cram-gate-2026-12-18` e5d0838; not released, not pushed)

WL142 item MS25: lane analyses ported into KWeave, controls on by default, the fixes of the WL142 verify round.
- Verify-round fixes (planted inputs of the independent verifier as tests, `tests/test_wl142_verify_fixes.py`):
  `gate` refuses a carried ledger without a sample column or with an empty sample (1); compares run_id / panel_md5 /
  count_store_md5 of the ledger with the call, another run only with `--ledger-equivalence key=reason` (2);
  re-evaluates carried C03 / C04 / C05 / C13 / C14 from their cells (a stored PASS with failing cells is FAIL_RULE) (3);
  needs C01, C03, C04 and C05 run for a PASS and writes `call_note` NOT_ASSESSED when no control ran (5).
  `followup`: an empty read set is "not followed: no reads", control depth under 5 is NOT_TESTABLE (4).
  `export --membership-registry-md5` pins the registry; a method_reference naming the table itself is refused (6).
  CRAM: the `@SQ M5` of the header is compared with the reference sequence where present (7).
- Controls that run by default (`kweave_measure/controls.py`, MANUAL 3.5): `discover` / `dosage` write
  `CONTROL_PLAN.tsv`, add NEG- absent words when the table has none, stop without single-copy controls, take
  `--no-control Cxx=reason`, `--min-control-sets`, `--array-classes`; `--no-gc-match` is written into every estimate
  row (`normalisation`, `default_controls_not_run`, `controls_maturity`). `gate --control-plan` enters NOT_RUN controls
  as NOT_TESTED (never allow-listed). Proposed control ids C20-C27 (`measure controls`). New estimate columns only;
  every other number of 0.4.4 is unchanged on the same inputs.
- `nkmer_cli.py measure <command>` (`kweave_measure`, MANUAL 17): ports of WL57 (identifiability, estimate, calibrate,
  passport), WL58 (evidence, sufficiency, precision, formula, cluster-report), WL59 (relationships), WL04
  (depth-dosage), WL38 / L31 (cohort-audit, pav), WL73 (copy-words), the WL01 k-mer side (array-controls), and the
  reviewer-proof default report (`report`; per-locus table, family events, dependency,
  confounders raw and adjusted, depth comments). All [EXPERIMENTAL]. Lane module md5s: `tests/measure/SOURCE_md5.tsv`;
  lane tests copied to `tests/measure/lane_test_*.py` (run them by name; the `hogweave_graph` and lane-adapter tests are
  not ported). Parity: the state rule gives the stored state of 4,470 / 4,470 WL57 cells and 8,850 / 8,850 L130 cells
  (COMPUTED).
- Tests: `tests/test_ms25_controls_default.py`, `tests/test_ms25_measure.py`, `tests/test_ms25_cohort.py`.

## 2026-12-18: branch `feat/wl142-cram-gate-2026-12-18` (from d50a594 + the README logo commit; not released, not pushed): nkmer 0.4.4

Closes the command-line gaps of the documentation review (WL142 item MS17). No counting, panel, state, gate or export
rule changed; every number of 0.4.3 is unchanged on the same inputs.
- `dosage --cram sample=file --cram-reference ref.fa [--samtools path] [--samtools-threads n]`: CRAM counted through a
  native samtools (`CramSource(launcher="native")`, full decode, no WSL, no shell; REF_PATH / REF_CACHE switched off so
  no reference is fetched). samtools, the reference and its `.fai` and each file are checked before the catalogue is
  built; the header `@SQ` lines are checked against the `.fai` before any record is used. New key
  `step:count_cram_native` [EXPERIMENTAL]: on the development machine samtools is not installed, so the BAM-against-CRAM
  identity test is skipped there {missing runtime dependency}; the pipeline is tested with a planted samtools stand-in
  (identical counts to the BAM reader, with and without base-quality masking and duplicate removal).
- `gate`: the gate table of one fish from stored tables (`nkmer/gate_run.py`). Computes C11-C18 (`gate_controls.py`),
  carries C01-C10 (and C19) from a stored ledger (`--ledger`, `--carry`), takes `--not-tested Cxx=reason` and the
  author's `--allow-not-tested`; reference binding and run columns (`--run-id`, `--count-store-md5`, `--panel-md5`,
  `--panel-version`) are written so that `export --gate` can bind it. New columns `run_state` (RUN / NOT_RUN),
  `control_source`, `computed_by_this_command`. A control without input stays MISSING (`FAIL_MISSING`, NOT_RUN): never
  PASS. One source per control (a control computed here and also given in the ledger is refused). Key `cli:gate` [TESTED].
- `followup`: the counting pass of the default follow-up (`nkmer/followup_pass.py`): plan of tiling words, one pass per
  fish (BAM, CRAM, or FASTA / FASTQ without placement) counting the tiling words and keeping the records of the plan
  regions, then `followup.default_followup` on the stored state rows. Keys `cli:followup`, `step:followup_counting_pass`
  [EXPERIMENTAL].
- `export --family-membership <table> --membership-registry <registry> [--membership-min-share x]`: the registered
  family membership on the command line (before: Python only).
- Templates for a new machine: `nkmer_paths.template.json`, `multik_paths.template.json` (no real path).
- Text only: the C11 row of `control-matrix` names the two-column rule of k-mer rows; maturity reasons of `cli:dosage`,
  `cli:export`, `cli:cram-plan` say which part each label covers (one label per key; labels unchanged).
- Docs: one version (0.4.4) in README, SPEC, MANUAL, INTERFACE; SPEC section 4 table of which code computes which control;
  SPEC section 12 written from `nkmer/maturity.py` (membership paragraph before the table); MANUAL sections for every
  command, option, word state, status word and table column; open decisions listed in SPEC section 10.
- Tests: `tests/test_wl142_commands.py`.

## 2026-12-17: branch `fix/crosshap-check-2026-12-17` (from 7f14c27; not released, not pushed)

- Closes the findings of the independent check of crosshap run r1 (its recount of the stored numbers had no mismatch):
  missing values of untestable array pairs are NA, not 0; best partners also on non-repeat and on specific words; NEG-1
  without mixed-label and held-out arrays; pass / fail rules for NEG-1 and NEG-2, set before r2; code commit and tree state
  in every header, a tree that is not clean is refused; column `array_membership_basis`; state and reason per k.
- New `crosshap --derive-from <run>`: these columns from the stored counts of a finished run, without a genome scan.
- Tests: 19 more in `tests/test_crosshap.py` (38); they detect the 10 code mutations that the earlier tests missed.

## 2026-12-17: branch `feat/crosshap-words-2026-12-17` (from master 6907017; not released, not pushed)

- New `nkmer.crosshap` and command `nkmer_cli.py crosshap` [EXPERIMENTAL]: cross-haplotype shared-word table, copy x copy
  and array x array (KWeave stage 1b of the ObjectWeave r3 plan). Settings fixed before any result: SPEC section 13.
- Input builder `pilot/crosshap_inputs_2026-12-17.py` (md5 of every source).
- Maturity keys `cli:crosshap`, `step:crosshap_copy_words`, `step:crosshap_array_words` ([EXPERIMENTAL]),
  `step:crosshap_label_seeded_membership` ([METHOD NOT YET CORRECT]); docs/MATURITY.tsv rewritten from the code.
- Tests: `tests/test_crosshap.py` (planted fixtures with hand-computed answers), added to the L09s group of
  `tests/run_package_tests.py`; full package run 17 Dec: 510 tests, all pass (docs/TEST_RESULTS_2026-12-17.tsv).
- Performance (9f25c28): threaded genome scan, 32 hash shards with a per-(k, basis) window spill to the scratch folder,
  pair table written in chunks; peak working set on the real run below 0.9 GB (k = 17 / 21) and 1.63 GB (k = 31, before
  the chunked pair table).
- First real run r1 (outside this repository, run folder `runs/kweave_crosshap/r1_2026-12-17` of WL126): 5,342 copies,
  667 arrays, k = 17 / 21 / 31, bases gene_span and cds, controls POS+ / NEG-1 / NEG-2 written; k = 31 tables come from
  the code between a566bca and 9f25c28 (same numbers by the equivalence tests).

## 2026-12-17: branch `fix/verify-2026-12-12`, closing fix K-N16 (not released, not pushed; version string unchanged 0.4.3)

From the closing-patch confirmation of 16 Dec 2026 (row K-N16).
- `membership.check_method_reference` opens the file named in `method_reference` (relative paths beside the registry, like
  `path`) and compares its md5 with the stated md5, as for the membership table. A missing file, a folder or another md5
  is refused. Before, only the form (path + 32-hex md5) was checked. `attrs['method_reference']` now holds the absolute
  path. The attrs / header carry the checked path and md5.
- Tests: `tests/test_closing_fix_2026_12_17.py`; the registry helpers of `test_membership.py`,
  `test_confirm_fix_2026_12_12.py` and `test_reverify_fix_2026_12_12.py` now write a real method-reference file with its md5.

## 2026-12-12: branch `fix/verify-2026-12-12`, closing patch (not released, not pushed): nkmer 0.4.3

Closing patch after the confirmation pass of b3c6ab4 (points N19-N24, the N15 / N16 remainders, one doc point).
Regression tests: `tests/test_confirm_fix_2026_12_12.py` (the verifier's reproductions). Numbers on valid inputs are
unchanged (valid-fixture comparison: see the hand-back).

- N19: fish ids must be printable ASCII without white space and without `;` `,` `=` (refused naming the id and the
  character); two fish ids that give one VCF / .fam id are refused; ids are never rewritten.
- N15 remainder: near-identical fish ids (case / zero padding) stay a warning, ids unchanged, and are listed in a header
  line (long, matrix, covariates, group files) as well as the manifest.
- N16 remainder: a membership registry row needs `method_reference` (path AND md5 of the table or run that produced the
  membership) for every accepted basis; family values of label form are counted (`n_label_form_values`) and reported in
  the header and manifest, not refused (an id can look like a word; SPEC).
- N20: a registered membership reports copies matched / not matched (header, manifest `family_membership`); 0 matched
  is refused; below `membership_min_share` (default 1.0) the gene_family files stay [METHOD NOT YET CORRECT]
  (`step:gene_family_membership_partial`) with the reason; `membership_basis` is never empty.
- N21: `export_all` reads the registry row and the file md5 again (`membership.recheck`); a frame is not trusted on its
  attrs, and a frame that differs from the registered file is refused.
- N22: a gate table without any binding column is UNBOUND: header line `# gate: UNBOUND {no assembly_version / panel /
  run columns}`, quality `PASS_UNBOUND` instead of PASS (VCF FT word with a FILTER line), maturity `step:gate_unbound`
  ([EXPERIMENTAL]) on every gated file; `require_bound_gate=True` / CLI `--require-bound-gate` (default ON in the CLI)
  refuses it.
- N23: `n_members_reference` 0 is refused for every estimator (also negative counts); coverage cells holding text (empty
  string, non-number) are refused naming column and row; the `copy_sum` reason names the column that is NA.
- N24: the `:<contig>:<start0>` suffix of a copy_key must equal the copy's annotation contig and start0 and lie within
  contig_lengths when given (`export.check_copy_key_coordinates`).
- Doc: a VCF INFO line of a link column (e.g. `GENE_FAMILY`) is written only when a feature in the VCF carries a value.
- Breaks against 0.4.2: the refusals above; quality / FT `PASS_UNBOUND`; manifest keys `family_membership`,
  `gate_unbound`, `call_gate.gate_bound`; registry column `method_reference`; CLI default refuses an unbound gate.
- Existing tests changed to the decided behaviour: the planted gates of `test_export.py`, `test_export_fix_2026_12_12.py`
  (K10) and `test_reverify_fix_2026_12_12.py` (N13) now carry a binding column; the registry helpers of
  `test_membership.py` / `test_reverify_fix_2026_12_12.py` give `method_reference`.

## 2026-12-12: branch `fix/verify-2026-12-12`, fix round 2 (not released, not pushed): nkmer 0.4.2

Fix round after the re-verify of 57e47b6 (points N1-N18). Regression tests: `tests/test_reverify_fix_2026_12_12.py`
(the verifier's reproductions; 34 of 36 fail on 57e47b6, the two others are guards), `tests/test_membership.py`.
Numbers on valid inputs are unchanged (valid-fixture export of the verifier: 91 / 91 rows, 81 values identical,
group_summary n / mean / median / sd identical, 2 / 2 VCF records).

Fixed:
- N1: feature-id collisions are checked over state AND estimate rows before an estimate row is superseded; an estimate
  row is superseded only when fish, feature id and native id are equal.
- N2: a selection (or `export_default`) never drops a cell: a fish x feature of the input without a row of the chosen
  combination gets a `NOT_ASSESSED` row (`tool_state` `NO_ROW_FOR_SELECTED_COMBINATION`, reason "no row for the selected
  combination (...)"); counted in the manifest (`n_cells_not_assessed_by_selection`) and the long-table header. A
  selection key whose column is empty in a part (e.g. estimate rows without a policy) is not applied to that part.
  `export_default`: a cell without a `yes` row is `NOT_ASSESSED` (0.4.1 exported `no` rows when nothing was duplicated).
- N3: the share rule applies to any value / not-found row that carries both coverage columns, for every estimator
  (estimator names stripped); covered > reference stops the export.
- N4: `gate_state` and `call_gate` are checked against the gate.py vocabularies; an unknown word, a FAIL_* gate_state
  with call_gate PASS, or PASS and FAIL rows for one call stop the export.
- N5: the gate's `assembly_version`, `panel_reference_sha256`, `panel_version`, `panel_md5`, `run_id`, `count_store_md5`
  columns (where the gate table carries them) are compared with the export's values; a mismatch or a missing export
  value stops the export. Gate fish not in the export, export fish without a gate row and gate rows matching no feature
  are counted (header) and listed (manifest). When a fish row and an all-fish row hold for one cell the LOWEST wins,
  unless the fish row declares `precedence = fish_specific_over_all`.
- N6: a member's gate FAIL reaches every parent feature of that fish (annotation `parent_feature_id`, else the family of a
  panel copy id): `call_gate` `FAIL_MEMBER`, withheld under the withhold rules ("member gate FAIL: n of m members"),
  quality `GATE_FAIL_MEMBER` under `flag`.
- N7: `group_summary` / `fixed_differences` use only rows that pass the gate rule (new columns `n_used`,
  `n_withheld_by_gate`; `# gate:` header line); without a gate the header says so and their label is lowered
  (`step:group_files_without_gate` [EXPERIMENTAL]).
- N8: the reference used is an input of the provenance with the sha256 READ from a SHA256SUMS file beside it (never
  recomputed); CLI `--reference` other than the default of `nkmer_paths.json` requires `--assembly-version`.
- N9 / N10 / N11: crosswalk notes from the copy map; `copy_key` column (`<Hap>:<gene id>` or
  `<Hap>:<gene id>:<contig>:<start0>` for an extra copy of one gene on one haplotype) is the documented way out of a
  copy-key collision; a copy without `<Hap>:<gene id>` is exported at level `locus` (every `copy:` id parses under the
  contract); annotation / crosswalk header: the gene id is the panel's annotation id of this assembly, not a key across
  genomes.
- N12: rows without a policy take `step:dosage_policy_not_stated` [EXPERIMENTAL]; files that carry panel-label
  `gene_family` values (annotation, set files, VCF) take `step:gene_family_panel_label` [METHOD NOT YET CORRECT] and say
  `membership_basis=panel label (not sequence-derived)` in the header / INFO description, unless
  `export_all(family_membership=...)` gives a registered membership table.
- N13: `LOW_RELATIVE_TO_COHORT` stays a value (state `VALUE`) with quality `FLAGGED` and VCF FT `LOW_REL_COHORT`; every
  FT word has a `##FILTER` line; the `VAL` FORMAT line says "not a copy number".
- N14: two accepted names of one attribute with different values (e.g. `family` and `broodstock_family`, `fish_id` and
  `sample`) are refused naming both; the fish column can be declared (`pedigree_fish_column=`, `--pedigree-fish-column`).
- N15: fish ids with leading / trailing white space are refused (state rows, estimate rows, pedigree); a fish without a
  group gets the contract no-group word `unassigned` with the reason in the new `group_reason` column and is in no group
  row; fish not in the pedigree are counted and listed in the manifest; near-identical fish ids (case / zero padding)
  raise a warning listing them (ids unchanged; `near_identical_fish_ids` in the manifest).
- N16: `membership.load_family_membership(path, registry=...)`: the table must be a row of a registry file (path, md5,
  copy_column, family_column, id_space, membership_basis); the md5 is read from the registry; a label / description /
  not-stated basis is refused. The 0.4.1 call `(path, md5)` is refused.
- N17: MRB063 header + run-time warning in `pilot/fc07e_mapq_bins.py` (bed step) and `pilot/fc07f_panel_extension.py`
  (`gene_body_intervals`); logic unchanged.
- N18: this file's aamultik line corrected (no slow-test marker exists); INTERFACE section 7 HOGweave row names
  `gene_family`; the round-1 hand-back test count was wrong (the nkmer suite then had 328 tests, not 345).

Breaks against 0.4.1 (exports only):
- New columns: `covariates.tsv` `group_reason`; `group_summary.tsv` `n_used`, `n_withheld_by_gate`. New `call_gate`
  value `FAIL_MEMBER`, quality word `GATE_FAIL_MEMBER`, `tool_state` `NO_ROW_FOR_SELECTED_COMBINATION`.
- Fish without a group: `unassigned` (0.4.1: `not in pedigree table`), and no group row for them.
- Copies without `<Hap>:<gene id>`: `locus:<native id>` (0.4.1: `copy:<native id>`).
- Quality of `LOW_RELATIVE_TO_COHORT` values: `FLAGGED` (0.4.1: `PASS`); VCF FT words joined by `;`.
- Maturity labels: rows without a policy and files with panel-label `gene_family` are lowered.
- Refusals that used to pass: white-space fish ids, disagreeing alias columns, gate words outside the vocabulary,
  gate tables bound to another run, covered > reference, CLI `--reference` without `--assembly-version`.
- `load_family_membership` signature: `(path, registry=..., copy_column=None, family_column=None)`.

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
  `tools/sync_from_lanes.py`) skip with that reason. No slow-test marker was added: `test_calibration` (about 18 s) and
  `test_otosynteny` (about 8 s) ran far below the 5-minute limit on the fix branch, so nothing was split (the verifier's
  300-s stops were not reproduced).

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
