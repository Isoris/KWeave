# Receipt: MAPQ intervals in the cohort stream counter (lane L09, engine `nkmer`), 2026-12-01

Worker: Fable coding worker (code + fixture tests only). Source: `..\L34_MAPQ_stratified_copy_resolvability\CHANGE_REQUEST_nkmer_MAPQ_bins_2026-12-01.md`
(the request lies in the lane folder, not in its RESULTS folder), `...\RESULTS\PASS_PLAN_six_MAPQ_intervals_2026-12-01.md`, author input
`..\AUTHOR_INPUT_HOGweave_2026-12-01.md` section E (intervals 0; 1-9; 10-19; 20-29; 30-59; >= 60). Rules: `F:\data\_WORK_CONTROL\LANE_COMMON_RULES_2026-11-30.md`.
**No CRAM / BAM read, no WSL call, no cohort pass, no install, no shared ledger touched, package not renamed.** Existing stores, caches and
results were opened read-only (one JSON and one pickle of the cohort run, to read their layout). Evidence words: every result below is
**TESTED** (fake streams made in the test files); nothing is VALIDATED. Items: `ITEMS_L09_nkmer_MAPQ_bins_2026-12-01.tsv` (15 items).
Backups taken before the first edit: `D:\_tmp_kmer_engine_F-C07b\before_MAPQ_bins_2026-12-01\` (the two scripts, RESUME_STATE.md).

## 1. What changed (file: functions)

| File | Change |
|---|---|
| `code\pilot\fc07c_stream_count.py` (edited) | new argument `--mapq-edges` (default `20`) and `--read-source` (label only). New functions `parse_edges`, `is_default`, `interval_labels`, `class_labels`, `group_names`, `group_definitions`, `legacy_map`, `class_table`, `classify`, `check_out_folder`, `save_array`. `_worker` takes the group list and the read-source label. `main(argv=None)`. Default mode = the old statements in the old order (same group expression, same `count_reads()` call, same RUN_META keys). |
| `code\pilot\fc07c_cohort_gfc.py` (edited) | `count` takes `--mapq-edges`, `--out-root`, `--read-source regions+unmapped`, `--bed`; new `set_out_root`, `edges_tuple`, `pipeline_text` (the bash pipeline as text; default = the old text character for character), `bed_fingerprint`, `wsl_d`, `store_groups`; `fish_done(fish, mapq_edges, read_source)`; `load_counts` reads an interval store through its `legacy_map`; `estimate` refuses a region store. `policies()` unchanged. Constants `LEGACY_GROUPS`, `DEFAULT_EDGES`, `COHORT_FISHD`. |
| `code\pilot\fc07e_mapq_bins.py` (new) | lane glue of the pass: `bed` (region list of route B), `run` (count + parity per fish, checkpoint, state file), `parity` (test T4), `bins` (table per fish), `status`. Pure functions `parity_exact`, `parity_region`, `bins_table`, `merge_points`, `legacy_sum`, `class_sum`. |
| `code\tests\test_fc07e_mapq_bins.py`, `test_fc07e_mapq_driver.py`, `mapq_fixture.py` (new) | tests T1-T3, parity functions of T4, refusals, checkpoint, command text. |
| `code\tests\data\fc07c_stream_count_before_MAPQ_bins_20261201.py` (new) | frozen copy of the script before the change (md5 6759faa36630ac3582845386677a85c5), the reference of T1. |
| `RESUME_STATE.md` | block "MAPQ intervals pass: PREPARED, NOT RUN, needs the author's go (WSL)" (appended; nothing else touched). |
| NOT changed | the package `nkmer` (no file of `code\nkmer\`), `nkmer_cli.py`, `fc07c_cohort_report.py`, every other pilot script, every existing test. |

## 2. Behaviour

- **Default** (`--mapq-edges 20` or no option): groups `N_lo, N_hi, D_lo, D_hi`, files `counts_<group>_q<q>.npy`, RUN_META keys and policy text as
  in the cohort run. The cohort driver's default command text is unchanged. The H regression (`fc07b_three_fish.py regress`) does not use these
  scripts and was not touched.
- **Interval mode** (`--mapq-edges 1,10,20,30,60`): each record goes to exactly one group `{N,D}_<class>`, N / D = duplicate flag 0x400 as now,
  class decided in this order: (1) flag 0x4 -> `unmapped` (or `unmapped_m20+`, see below); (2) MAPQ 255 -> `m255`; (3) the interval
  `m0, m1-9, m10-19, m20-29, m30-59, m60+` (the last ends at 254). 18 groups, both base-quality thresholds as now (0 and 20).
- **Unmapped and MAPQ 255 are classes of their own** (in the default mode both are inside "lo"). The change request has two sentences on this
  ("m0 incl. unmapped" and "unmapped kept APART from MAPQ 0"); the coder brief decides: apart. {definition}
- **`unmapped_m20+`** (my addition, 2 extra groups): the default rule looks at the MAPQ field only, so an unmapped record that carries
  20 <= MAPQ < 255 sits in "hi" in the stored arrays. Such records are not expected from bwa / samtools, but one of them would break the
  exact parity T2 / T4 with no way to see why; with this class the sum is exact in every case and the class should read 0 on real data.
- **Counting unit not changed**: one record = one primary alignment line (`-F 0x900`); each read of a pair is one record; a word occurring n times
  in a record adds n; both strands. Written in the docstring and in RUN_META `counting_unit`. "Each read counted once" in the author's sense
  (one count per read or per fragment for a word) is NOT what the engine does today, and was not introduced. {definition}
- **Exact sums** (`legacy_map` in RUN_META, only when 20 is an edge): lo = m0 + m1-9 + m10-19 + m255 + unmapped; hi = m20-29 + m30-59 + m60+ +
  unmapped_m20+; for N and D.
- **Never over an existing store**: the glue refuses an output folder that holds arrays of another group set, other edges or another read
  source; the driver refuses any non-default mode in the cohort folder (before WSL is touched) and `--out-root` equal to the cohort folder.
- **Checkpoint / resume**: the per-fish folder (arrays written to `.tmp` and renamed, RUN_META.json `complete = true` last, DRIVER_OK.json by the
  driver). `fc07e_mapq_bins.py run` skips a counted fish, counts a stopped fish again, and rewrites `<root>\RESUME_mapq_bins.md` after every
  fish. `bins` skips a fish whose table exists.
- **One shared word index per worker in interval mode**: with `count_reads()` each group thread builds its own index (about 70 MB for
  1.54 M words; arithmetic from the array sizes: 33.5 MB bitmap + 3 x 12.3 MB): 18 groups x 2 workers = about 2.5 GB in the WSL VM, against
  0.56 GB today and the 3,000 MB rule. The interval mode therefore builds ONE `core.KmerIndex` per worker and calls `core.count_read_stream`
  per group (the two calls `count_reads()` makes without a cache): about 0.3 GB per worker. The pass plan's "0.2 GB + 0.1 GB" did not count
  the per-group indexes. Default mode: unchanged (`count_reads()`). Equality of the two paths is what T2 tests. {memory}

## 3. Schema of the new store (`<root>\fish\<FISH>\`)

`counts_<group>_q<q>.npy`: int32, one value per word of `panels\UNION_words.npy` (1,541,182 words, same order), q in {0, 20};
group in `{N,D}_{m0, m1-9, m10-19, m20-29, m30-59, m60+, m255, unmapped, unmapped_m20+}` = 36 arrays, about 222 MB per fish (6.2 MB each).
`RUN_META.json`: the keys of the default mode except `mapq_split` (fish, n_words, words, words_hash, source_id, qs, groups, started, python,
read_source, policy_text, report_<group>_q<q>, records, bases, duplicates, unmapped, qcfail, no_quality, mapq_ge20, mapq255, no_seq,
seconds_stream, seconds_total, finished, max_records, complete) plus `legacy_split` (20), `mapq_edges`, `group_definitions`, `legacy_map`,
`legacy_map_note`, `counting_unit`, `group_records`, `group_bases` (records and bases per group; they add up to `records` / `bases`).
Driver files as now (LAUNCH.json with mapq_edges / read_source / bed, LOG.txt, samtools_view.err, DRIVER_OK.json, cram_header_SQ_PG.txt).
Added by `parity`: `PARITY.json`, `PARITY_<FISH>.tsv`. Added by `bins`: `MAPQ_BINS_<FISH>.tsv` = one row per base quality x duplicates x
MAPQ class (9 classes + ALL) x word class (16 family-panel classes, 2 control sets, NEG- absent words) [x control set for the normalized
columns]: n_words, records_in_class, word_count_sum, word_count_sum_all_classes, share_of_all_classes, n_words_seen, and per control set
abundance_control_same_class / abundance_control_all_classes (engine `panel_dosage`, estimator ratio_of_sums, zeros kept; the zeros-excluded
value, ratio, status and qc flags beside each), control_set_valid_for_read_source, estimand.

## 4. Tests (fake streams; machine at 100 % CPU and about 200 MB free memory during the round)

`cd code; $env:PYTHONDONTWRITEBYTECODE='1'; $env:TMP='D:\_tmp_kmer_engine_F-C07b'; python -B -W ignore -m unittest tests.<file>`

- T1 (default = the script before the change): the frozen copy and the new script on the same 5,025-record stream: 8 arrays byte-identical,
  same file list, RUN_META same keys in the same order and same values (times apart). The change request names a 200,000-record slice of
  CGA315 for T1: that needs reads; it is the first command of the execution step, not run here.
- T2 (additivity): interval sums = default lo / hi arrays word by word, N and D, q 0 and 20; every one of the 36 interval arrays equals an
  independent count written in the test file (pure Python, own class rule, own masking); per-group record and base totals equal an
  independent tally; `parity_exact` passes and, NEG- cell, names the group when one count of one array is changed by 1.
- T3: 25 hand-made records (MAPQ 0, 1, 9, 10, 19, 20, 29, 30, 59, 60, 254, 255; unmapped with MAPQ 0 / 19 / 20 / 60 / 255; 0x400; 0x200;
  paired flags) each counted in its expected group only, through the script; `classify` and the edge parser alone; refused edge lists.
- T4 (functions of the execution step, on fixtures): full route PASS against a default store; region route: a family that loses half of
  its MAPQ < 20 records FAILS (recovery < 0.995, MAPQ >= 20 share up by > 0.01) while the other family PASSES; a region store that lost
  nothing passes. The real first-fish run is NOT done (needs the go).
- Others: refusals (4 cells, files unchanged), checkpoint (`fish_done` per mode; a stopped fish; a `--max-records` store), default pipeline
  text equal to the old text, region pipeline text, `load_counts` through `legacy_map`, `bins` table sums = stored two-way totals,
  classes add up under the all-classes control, `merge_points` against a plain merge.

Whole L09 suite at the end, one file at a time, final code (log `D:\_tmp_kmer_engine_F-C07b\LOG_MAPQ_bins_full_suite_2026-12-01.txt`;
per file `LOG_MAPQ_bins_suite_<file>.txt`); 188 tests, all pass (165 existing + 23 new):
```
test_fc07e_mapq_bins | Ran 13 tests in 208.201s | OK | wall 260 s
test_fc07e_mapq_driver | Ran 10 tests in 570.147s | OK | wall 666 s
test_fc07c_fixround | Ran 18 tests in 23.815s | OK | wall 54 s
test_fc07b_gate | Ran 13 tests in 33.748s | OK | wall 102 s
test_fc07b_stream | Ran 23 tests in 71.098s | OK | wall 127 s
test_fc07b_panel | Ran 17 tests in 66.103s | OK | wall 191 s
test_fc07b_controls | Ran 5 tests in 51.985s | OK | wall 126 s
test_fc07b_depth_mechanics | Ran 7 tests in 13.223s | OK | wall 133 s
test_fc07b_depth_cells | Ran 3 tests in 41.873s | OK | wall 61 s
test_fc07b_depth | Ran 1 test in 69.588s | OK | wall 89 s
test_addendum1 | Ran 26 tests in 60.684s | OK | wall 84 s
test_nkmer | Ran 52 tests in 169.212s | OK | wall 216 s
SUITE_DONE
```
Five-minute rule: `test_fc07e_mapq_driver` took 87 s (first run alone), **570 s (inside the suite run above: over the limit)** and 174 s (rerun
alone after the last one-line edit of the driver, 10 tests OK). The time is the start of the script's worker process (three script runs
in that file: 20 + 8 + 25 s in the first run, 117 + 169 + 197 s in the suite run), on a machine at 100 % CPU with about 200 MB of free
memory; the counting itself takes under a second. `test_fc07e_mapq_bins`: 222 s and 208 s. {machine load}

## 5. What an independent verifier should attack

1. **T1 is a fixture.** The real-slice form (200,000 records of CGA315 through the old and the new script) was not run and the driver
   has no switch for the old script (it always calls the new one). What covers it on real reads after the go: T4 of route A on the first
   whole fish (interval sums against the arrays the OLD script stored, every word); and, if wanted, the frozen copy in `tests\data` can be
   given the same slice by hand in WSL.
2. **The shared index path of the interval mode** is not the `count_reads()` call of the default mode. Fixture equality is exact (T2); on real
   reads only T4 shows it. If T4 fails on the first fish, suspect this first, then `unmapped_m20+` (should be 0 records: read `group_records`).
3. **18 counting threads per worker** (one per group, as the change request asks) instead of 4: time and memory in WSL are NOT measured.
   The claim "time is driven by the reads" is the change request's, not tested. First fish alone, then project (RESUME_STATE block).
4. **`cmd_bed` was never executed** on the real cache / LiftOn table / GFF (only `merge_points` is tested). Contig names of the v1.0.2 GarMac
   cache (`C_gar_*`) are assumed to be the names of the Gar v1.0 .fai (a wrong name raises KeyError in `merge_regions`, it does not pass
   silently). BED size unknown until it is run. It reads the reference cache without writing (a word missing from the cache stops the step).
5. **Region route, controls**: the genome-wide unique control set lies outside the BED; only the BUSCO-subset set is usable
   (`control_set_valid_for_read_source`). The gate of the change request is per family only; the control rows are written "reported".
   A family can pass the gate while its normalized abundance is biased if the BUSCO-subset control words are not fully recovered: read that row.
6. **Region pipeline text** `{ view -M -L bed cram && view cram '*'; } 2> err | cut | glue` was never run. `nkmer\cramsource.py` joins the
   two calls with `;` (a failure of the first call is then not seen by pipefail): not changed here (engine file), reported.
7. **Mac-only word classes** have no Gar locus: in the region route their reads are found only where the aligner placed them; the gate
   treats the family as one unit (Gar + Mac-only words together); the per-class rows are in the parity table.
8. **`bins` normalization** calls `panel_dosage` with the control counts of ONE MAPQ class: for narrow classes (m1-9, m255, unmapped) most
   control words read 0, the GC-class trimmed mean can be 0 and the row is then NOT_COUNTED / NaN, by construction. Not run on real stores;
   cost not measured (20 engine calls per policy, 24 s each on the cohort panels by the F-C07c receipt = about 8 min per fish, a projection).
9. **`estimate --out-root`** on an interval store was exercised only through `load_counts` (fixture); the full `cmd_estimate` was not run.
10. The driver tests import `fc07c_cohort_gfc.py`, which imports lane L16's `w25_formula` from F: (skipped with a message if not importable).
11. The record-count rule of `CramSource` (`expected_records`) is not used by this glue (as before): a truncated stream is caught by the
    samtools exit code (pipefail) and, for route A, by the parity on record totals.

## 6. Limitations

- Nothing was counted on reads. Evidence level of every item: TESTED (fixture) or IMPLEMENTED; the pass and T4 on a real fish are execution steps.
- The interval mode is exact only as a re-partition of the SAME stream: parity with the stored arrays holds if the CRAM, samtools version and
  flags are those of the cohort run (RUN_META `source_id` carries the CRAM fingerprint; compare `records`).
- With edges that do not hold 20 the default lo / hi groups cannot be rebuilt (`legacy_map` null; `load_counts` and `parity` refuse).
- `bins` writes sums and two normalizations; which one is of record is not decided (A1). No figure, no cohort table, no report file.
- Test time: the new driver test file passed the 5-minute limit in one of three runs (570 s; 87 s and 174 s in the others), see section 4:
  each script run starts a real worker process, 8 to 197 s on this machine. A follow-up could build the three stores of that file without
  a process (the independent counter of the fixture), at the price of testing less of the script.
- The two new roots are on D: (`...\L34_MAPQ_2026-12-01\mapq_bins`, `...\mapq_bins_regions`): 222 MB per fish, 6.7 GB for 30 fish per route.

## 7. Open points for the author / coordinator (not decided here)

- A1 normalization of record per interval (both written). A2 route: full decode (14.5 h at the cohort rates, 5 batches of 6 fish) or
  region-first (BED size and rate unknown until `bed` and the first fish are run; gate per family).
- Whether `unmapped_m20+` should stay as a class (it exists only for exact parity) or be folded into `unmapped` once T4 has passed on real data.
- Whether the author's "each read is counted once" asks for a change of the counting unit (per read / per fragment presence). Not done; it
  would change every stored number and needs its own request.
- The go for WSL; the commands are in `RESUME_STATE.md`, block "MAPQ intervals pass: PREPARED, NOT RUN, needs the author's go (WSL)".
