# Receipt F-C07c: fix round of the five MUST points of REVIEW_F-C07b_2026-12-01 (lane L09, nkmer 0.3.0 + fix round)

Worker: Opus, overnight job of 1 Dec 2026 (machine clock reads 30 Nov 06:00-07:00). Review read in full:
`VERIFY_F-C07b_2026-12-01\REVIEW_F-C07b_2026-12-01.md`. Rules: `F:\data\_WORK_CONTROL\LANE_COMMON_RULES_2026-11-30.md`.
Backup of every file changed, taken before the first edit: `D:\_tmp_kmer_engine_F-C07b\fixround_before\code\` (whole code folder),
`...\fixround_before\F-C07b_tables\` (the I / H tables of 30 Nov before they were rewritten), `...\fixround_before\RESUME_STATE.md`.
Evidence words: TESTED = synthetic fixture; nothing in this receipt is VALIDATED.

## 1. Result in one paragraph

All five MUST points are fixed by small edits; each has POS- and NEG- tests (18 new tests, `code\tests\test_fc07c_fixround.py`,
pass). The verifier's attack script now refuses or flags every defeat of the five points (table in section 3). Every engine test file,
`test_nkmer.py` included, was run one at a time and passes: 165 tests (section 4). PART 1 PASSES; Part 2 was started after it. The three pilot fish's gate table
was rewritten from the stored results (section 5): every fish now FAILS its gate (as it should with an empty allow-list), where the
30 Nov table showed all controls declared and C14 as RUN.

## 2. The edits (file: what changed)

| MUST | file(s) | change |
|---|---|---|
| 1 gate | `nkmer\gate.py`, `nkmer\settings.py` | `GATE_RULES` = per-cell pass rules evaluated BY THE LEDGER from cell values (C03 / C04 each part within 1 +- 0.20; C05 called / tested <= 0.05 per NEG- category; C13 recovered >= 0.99 and change < 0.01 per cell; C14 recovered >= 0.80 per POS- cell); `run()` refuses an empty evidence path, refuses a control with a rule but no cells, and (real fish) refuses a fixture / synthetic result (word check + `evidence=` argument); `check_gate()` fails on MISSING, on NOT_TESTED unless the id is in `Settings.gate_allow_not_tested` (new, EMPTY by default) or the `allow_not_tested` argument, on FAIL of any rule, and on a call without reference binding; `gate_table()` = the same verdicts as a table without raising (columns result, n_cells, cells, gate_state, call_gate, assembly_version); `fish_report` gives the C03 / C04 / C05 cells. |
| 2 read_source | `nkmer\stream.py`, `nkmer\dosage.py`, `nkmer\readers.py`, `nkmer_cli.py` | `store_ident()`: the count-store identity carries `read_source` (for `full` the historical identity is kept, so the stores counted before stay usable; every other mode adds `||read_source:<mode>`); `resolve_read_source()`: explicit argument, else the source's attribute, else 'not declared' (never 'full'); a cache refuses an undeclared source; `StoreSource` without a manifest label = not declared; `BamSource` / `FastxSource` take `read_source=` (the CLI declares 'full'). |
| 3 bait | `nkmer\stream.py`, `nkmer\dosage.py` | `check_bait_containment()` is called by `scan_records` and `count_reads` before any counting: a bait `StoreSource` runs `check_panel` (BaitSet from the argument or the store), and a source id that names a bait store with any other stream is refused. |
| 4 GC support | `nkmer\normalise.py`, `nkmer\panel.py` | `ClassTrimmedMean.n_by_class` = the model's own count (finite, zero rule applied, after the top trim); `model_class_support()` and `borrow_flags()` (nearest class, extrapolated, smooth-borrowed); `panel_dosage` fits BOTH zero-rule models, writes support per rule (`n_controls_<rule>`, `supported_<rule>`, `basis_<rule>`), `share_unsupported_<rule>`, `qc_flags_<rule>`, and puts the other rule's flags in `qc_flags` as `ZEROS_EXCLUDED_*`. Region-balanced median flagged `NOT_APPLICABLE_ARRAY_TARGET_MORE_THAN_HALF_WORDS_ZERO` when > 50 % of words read 0 (decision 26). |
| 5 reference | `nkmer\stream.py`, `nkmer\panel.py`, `nkmer\gate.py`, `nkmer\depth.py` | `check_reference_binding()` in `scan_records`, `count_reads`, `panel_dosage`, `fish_report` (via `ControlLedger.bind_reference`) and `estimate_depth`: a mismatch is refused at once; an unbound call writes `assembly_version = NOT_BOUND` + flag `REFERENCE_NOT_BOUND` in every row and fails the gate. |
| SHOULD 9 | `nkmer\depth.py`, `settings.py` | MAPQ 255 counted only in `MAPQ0_included` unless `depth_mapq255_counts_as_high=True`. |
| SHOULD 6 | `nkmer\depth.py` | depth settings reach `class_median` / `class_smooth`; `control_centre` text from the fitted model (one line each). |
| SHOULD 10 | `nkmer\cramsource.py`, `nkmer\stream.py` | 'regions+unmapped' worded "UNPLACED records only (mate-mapped unmapped reads are placed at the mate)". |
| I rows | `code\pilot\fc07b_three_fish.py` | every pilot row names the assembly version: "fClaHyb_Gar v1.0 frame (W25 historical panel + CRAMs); NOT the assembly of record v1.0.2", bound to the sha256 of that file; C14 and C18 are NOT_TESTED with the reasons of the review (D2); evidence paths are full paths; the gate table is written with `gate_table()` (verdicts kept, never hidden). |
| tests | `code\tests\test_fc07c_fixround.py` (new); `test_fc07b_gate.py`, `test_fc07b_stream.py`, `test_addendum1.py`, `test_nkmer.py` | new tests; old tests now declare `read_source` for cached sources, give the BaitSet for a bait sub-panel, and expect the new gate messages. |
| pilot glue | `code\pilot\fc07b_region_parity.py` | read_source declared in its cached reads (needed by fix 2). |

Not changed (SHOULD points that are not one-line fixes, left listed): 7 (K6 no-GC value as the k-mer / depth denominator), 8 (regions
for multi-copy words: only the flag of decision 26 added), 11 (control screen own vs both haplotypes: author decision), 12 (rewrite of
the eleven sentences of the 30 Nov receipt: this receipt supersedes them, see section 6), notes 13-15 (QC-fail 0x200 counted under every
policy: now written in the Part 2 policy text).

## 3. Verifier's attack fixtures, before / after

`python -B VERIFY_F-C07b_2026-12-01\fixtures\attack_fc07b.py` (the script rewrites its own result file; the verifier's original file
was restored after the run). Before = `RESULTS\fixround_F-C07c_2026-12-01\ATTACK_RESULTS_before_fixround.tsv`; after =
`...\ATTACK_RESULTS_after_fixround_run1.tsv`.

| case | MUST | before | after |
|---|---|---|---|
| A1a region store answers a full-decode request (same explicit source_id) | 2 | DEFEATED (425 / 425 from the region store, sum 0 vs 4,564) | HOLDS: n_from_cache 0 / 425, sum 4,564 = true full decode |
| A1c plain record list labelled 'full' | 2 | DEFEATED | HOLDS: 'not declared' (and refused when a cache is used: new test) |
| A3b scan_records on a bait store, 394 words outside the bait set | 3 | DEFEATED (no error, 0 vs 3,845) | HOLDS: BaitContainmentError |
| A3c count_reads through a bait store id, words outside | 3 | DEFEATED (394 zeros written to the cache) | HOLDS: refused, nothing cached |
| A4a all 19 controls NOT_TESTED 'not done' | 1 | DEFEATED (gate passes) | HOLDS: gate fails, every control FAIL_NOT_TESTED |
| A4b NEG- absent words 100 % seen + 11 controls RUN without evidence | 1 | DEFEATED | REFUSED at the first `led.run(c)` without an evidence path (ControlGateError; the script stops case A4 there and prints ERROR); the 100 %-seen C05 FAIL is tested in `test_NEG_absent_words_seen_fail_C05_POS_absent_zero_pass` |
| A4c NEG- control split at 2.0 recorded RUN | 1 | DEFEATED | not reached in the script (A4b raises first); the same planted case is `test_NEG_control_split_far_from_one_fails_C03`: C03 = FAIL, gate fails |
| A5a zeros-excluded depth borrowed from class 16 silently | 4 | DEFEATED (flags empty) | HOLDS: flags `ZEROS_EXCLUDED_CLASS_BELOW_MIN_CONTROLS;ZEROS_EXCLUDED_NEAREST_CLASS` (the zeros-kept rule has 298 controls after the trim: supported) |
| A5b class with exactly 200 controls called supported | 4 | DEFEATED | HOLDS: supported False (199 after the trim), share unsupported 1.0, flags GC_CLASS_BELOW_MIN_CONTROLS + GC_NEAREST_CLASS |
| A5c 400 NaN controls called support | 4 | DEFEATED | HOLDS: supported False, 0 controls |
| A6a class_median / class_smooth ignore the depth settings (SHOULD 6) | - | DEFEATED (NaN) | HOLDS: finite, centre text "min 5 per class" |
| A6b MAPQ 255 in every bucket (SHOULD 9) | - | NOTE | MAPQ 255 only in MAPQ0_included (>= 1 / >= 20 NaN) |
| A1b, A1d, A1e, A2, A3a, A5d | - | HOLDS | HOLDS (unchanged) |
| A1f header not checked when the store answers | - | NOTE | NOTE (not in the MUST list; unchanged) |

Reference binding (MUST 5) has no case in the attack script; `TestReferenceBinding` covers it (mismatch refused in panel_dosage,
fish_report, scan_records, estimate_depth; bound rows carry the version; unbound rows NOT_BOUND + flag + gate failure).

## 4. Tests (one file at a time; logs `D:\_tmp_kmer_engine_F-C07b\LOG_fixround_tests_2026-12-01*.txt`)

| file | tests | result | seconds |
|---|---|---|---|
| test_fc07c_fixround (new) | 18 | OK | 12 |
| test_fc07b_gate | 13 | OK (after the expected-message update) | 9 |
| test_fc07b_stream | 23 | OK (after read_source / BaitSet declared) | 14 |
| test_fc07b_panel | 17 | OK | 15 |
| test_fc07b_controls | 5 | OK | 16 |
| test_fc07b_depth | 1 | OK | 46 |
| test_fc07b_depth_cells | 3 | OK | 30 |
| test_fc07b_depth_mechanics | 7 | OK | 11 |
| test_addendum1 | 26 | OK (after read_source declared) | 26 |
| test_nkmer | 52 | OK on the second run (first run: 1 error = the CLI self-test cached simulated reads without read_source; `nkmer_cli.py` selftest now declares 'full'); `python nkmer_cli.py` SELF-TEST PASS | 67 |

First run before the test updates: 9 errors / 1 failure, every one the intended refusal (undeclared read_source with a cache, a bait
sub-panel without its BaitSet, the old gate message): evidence that fixes 1-3 act on the existing call sites.

## 5. Pilot tables rewritten from the stored results (no read counted)

`python code\pilot\fc07b_three_fish.py regress`: H REGRESSION PASS (12 stores answered by the changed engine without opening a stream,
397,225 words equal, 1,026 table values equal). Still a store read-back + formula regression, not a recount (review D9 stands for
the 30 Nov counting code; the Part 2 run recounts the W25 words on real reads: see the Part 2 report).
`python code\pilot\fc07b_three_fish.py dosage` (2 min; log `D:\_tmp_kmer_engine_F-C07b\LOG_fixround_pilot_tables_2026-12-01.txt`):
- all 432 estimate rows: every number (estimate, both zero-rule columns, bootstrap) EQUAL to the 30 Nov table (max difference 0.0);
  200 rows changed flags only: the spacer rows now carry GC_CLASS_BELOW_MIN_CONTROLS + GC_NEAREST_CLASS (+ the ZEROS_EXCLUDED_* pair),
  the borrowed class-4 depth the review found (D5), and the region-balanced rows of hairpin / junction / spacer carry
  NOT_APPLICABLE_ARRAY_TARGET_MORE_THAN_HALF_WORDS_ZERO (decision 26). Every row names "fClaHyb_Gar v1.0 frame ...; NOT the assembly of
  record v1.0.2".
- gate table `D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\F-C07b_2026-11-30\I_control_gate_per_fish.tsv`:
  call gate FAIL for CGA315, CGA248, CGA310. Per control: C03 10 / 10 cells pass and C04 4 / 4 cells pass in each fish; C05 PASS in
  CGA310 (0 of 10,000 NEG- absent words seen) and FAIL_NOT_TESTED in CGA315 / CGA248 (no NEG- pass was counted for them);
  C13, C14 (fixture only), C15-C17, C18 (no exclusion mask on the W25 set), C19 FAIL_NOT_TESTED in all three; C01, C02, C06-C12 RUN
  (reported). Before this round the same table read "all controls declared" with C14 = RUN.

## 6. Sentences of the 30 Nov receipt that this round supersedes

"Control gate IMPLEMENTED_TESTED" now holds as worded (pass rules applied per cell, tested); the gate table of record of the three
fish is the rewritten `I_control_gate_per_fish.tsv` (gate FAILS); "read_source part of the source identity" now holds for every path
(tested); "a panel outside the bait set is refused" now holds for every counting path (tested); "GC support 0 %" must be re-read from
the rewritten `I_GC_class_support_<fish>.tsv` (model's own count, per zero rule); H = "store read-back + formula regression".

## 7. Items

`ITEMS_L09_F-C07c_2026-12-01.tsv` (lane folder): FX01-FX05 (MUST 1-5) TESTED, FX06-FX08 (SHOULD 6, 9, 10) TESTED, FX09 pilot gate
table rewritten (IMPLEMENTED; real data, gate FAILS), Part 2 items P2-*.

## 8. Engine edits made during Part 2 (after Part 1 passed), with tests rerun

- `nkmer\gate.py` fish_report: no crash when no row could be estimated (the zeros-excluded column is absent then); found on a
  300,000-record test stream.
- `nkmer\normalise.py` ClassTrimmedMean.depth: computed once per distinct GC class and mapped back (speed only: panel_dosage on
  the 1.0 M family words went from 48 s to 24 s); borrow_flags uses unique basis values. Results identical by construction.
- Rerun after these edits: test_fc07c_fixround 18 OK, test_fc07b_gate 13 OK, test_fc07b_panel 17 OK, test_fc07b_controls 5 OK,
  test_fc07b_depth_mechanics 7 OK. Not rerun after them: test_nkmer, test_fc07b_stream, test_addendum1, test_fc07b_depth(_cells)
  (they do not call the changed functions' new branches; a later worker can rerun them in ~3 min).

## 9. Part 2 (cohort run) in short; the report is `RESULTS\REPORT_cohort_copy_number_v102_2026-12-01.txt`

- Region parity on the three pilot fish (WSL, 82-88 s per fish): junction / hairpin / control words >= 0.995 recovered, estimates
  unchanged; spacer words of CGA315 0.986 recovered, units_spacer -1.4 % -> decision 11 criterion missed; the families were not in
  the region list -> full decode for every fish (`...\F-C07b_2026-11-30\region_parity\REGION_PARITY_three_fish.tsv`).
- Panels on v1.0.2 (545 s): 7 families by discover(); 0 of 31,936 W25 miR-430 words changed on v1.0.2; 1 of 365,289 W25 control
  words no longer Gar count 1; 10,000 / 10,000 NEG- words absent from v1.0.2; union 1,541,182 words.
- Real-read regression of the NEW counting path (answers review D9): for CGA315, CGA248, CGA310 all 397,225 W25 words equal to the
  L16 arrays (q0 and q20, non-duplicate and duplicate-only) and record totals equal; for every fish counted the W25 formula
  reproduces all 22 columns of the historical 30-fish jellyfish table exactly.
- At hand-back 13 of 30 fish counted and estimated; the driver keeps running (RESUME_STATE.md). Every row's call gate FAILS
  (C11-C19 NOT_TESTED, allow-list empty): no row is an estimate of record.
