# Receipt: additional panels beside the L09 word list + reference-fish parity (lane L09, round 2), 2026-12-01

Worker: Fable coding worker (code + fixture tests only). Source: the coordinator's round-2 message of 1 Dec (author decision: every gene
family inside a candidate inversion gets per-fish estimates), `..\L41_families_inside_inversions_panel_extension\RESULTS\PASS_EXTENSION_NOTE.md`,
its `RESUME_STATE.md` and `code\s4_panel_extension.py`, and my receipt `RECEIPT_nkmer_MAPQ_bins_2026-12-01.md` (round 1).
**No CRAM / BAM read, no WSL call, no pass, no install, no shared ledger touched; the package `nkmer` (code\nkmer\) is not edited.**
Evidence words: every result is **TESTED** (fake streams and hand-made panel folders); nothing is VALIDATED.
Items: `ITEMS_L09_nkmer_extra_panels_2026-12-01.tsv` (10). Backups before the first edit: `D:\_tmp_kmer_engine_F-C07b\before_extra_panels_2026-12-01\`.

**Blocker found while reading {missing input}:** the L41 panel folders do not exist. `D:\_WL_GFC_SD_closure_2026-11-29_data\L41_2026-12-01\panels\`
is empty (L41 stopped on memory before its reference pass; only `GENES_panel_targets_L41.tsv`, 15 targets, and the gene-body BED exist).
The code below was therefore written against the layout that `s4_panel_extension.py` WILL write, and no real panel was loaded.

## 1. What changed (file: functions)

| File | Change |
|---|---|
| `code\pilot\fc07f_panel_extension.py` (new) | `find_panels`, `load_extra_panel` (load check, refusal = `PanelSpecificityError`), `overlap`, `extend_root` (extended panels root), `gene_body_intervals`, `candidate_word_intervals` (regions of an extra panel). |
| `code\pilot\fc07c_stream_count.py` | `check_out_folder(..., words_hash)`: a folder whose store was counted on another word list is refused (both modes). Nothing else. |
| `code\pilot\fc07c_cohort_gfc.py` | `--panels-root` on count / estimate; `set_panels_root`, `extended_panels`, `union_hash`, `load_roles`; `fish_done(..., words_hash)`; `cmd_count` treats another word list like a new mode (new `--out-root` required); `COHORT_PANELS`. Default command text unchanged. |
| `code\pilot\fc07e_mapq_bins.py` | new subcommand `extend`; `--panels-root` on bed / run / parity / bins / status; `--reference-root` on run / parity; `word_maps`, `reference_dir`, `extra_panel_parts`, `summarise_parts`, `gate_message`; `parity_exact(new_idx)`, `parity_region(ref_map)`; `bins_table` adds `panel_set`, `n_words_in_other_classes`; `cmd_bed` adds the extra panels and a per-panel table. |
| `code\tests\test_fc07f_extra_panels.py` (new), `mapq_fixture.py` (one line: the fixture genome is kept) | 22 tests. |
| `RESUME_STATE.md` | block "Extended-family + MAPQ-interval pass: PREPARED" (appended). |

## 2. How additional panels are carried (the smallest change)

The stream counter counts ONE sorted word list and was left that way. Additional panels are a NEW **extended panels root**:
`UNION_words.npy` (L09 list + the words of the extra panels), `WORD_ROLES.pkl` (the L09 rows re-indexed + one row per word and extra
panel), `PANEL_OVERLAP.tsv`, `WORD_ROLES_summary.tsv`, `PANELS_manifest.json`, `EXTRA_PANELS.json`. Every step takes it with `--panels-root`.
- **Both modes**: the counter is called with the extended list in the default mode (four groups) and in the `--mapq-edges` mode alike.
- **New store names**: an extended list always needs a new `--out-root`; the cohort folder is refused before WSL is touched; a folder
  holding a store of another word list is refused by the counter itself (RUN_META `words_hash`), in both directions. The L09 panels folder
  is never written; an extended root that already holds another word list is refused (stores may be indexed on it); the same panels
  twice = nothing rewritten.
- **Identifiers**: extra rows carry `family` = panel id (e.g. NLR_A18), `word_class` = `<panel>|Gar_words` / `<panel>|Mac_only_words`,
  `role` family_panel, `multiplicity`, `n_units` (n_gar / n_mac of L41_INFO.json), `unit`, `panel_version`, `panel_set` (L41 / L09_cohort),
  `panel_dir`. `load_counts` returns arrays on the extended list; `load_roles` gives the roles; `estimate`, `parity` and `bins` are driven
  by the roles, so every new class appears with its family. Target (copy) identifiers are not in the roles (as for the L09 families):
  they stay in each panel's `targets_<panel>.tsv` / `marker_copy_incidence.tsv`, whose folder is in `panel_dir`.
- **A word in more than one panel** is one word of the list: counted once in the reads; that count enters the sums of EACH panel that
  holds it (one roles row per panel). Rows are flagged (`n_classes_with_word` > 1, `shared_with_classes`), the pairs are in
  `PANEL_OVERLAP.tsv` (word classes a / b, number shared, sizes, shares, kind: two families / panels, two classes of one family, control
  sets), and `bins` writes `n_words_in_other_classes` per class. Sums over panels therefore double-count shared words: never add families.
  The real overlap table (the two NLR catalogue labels) cannot be reported: no panel exists yet; `extend` prints it.

## 3. Load check of a panel (refusal on mismatch; nothing is written when one panel fails)

Checked: `run_manifest.json` reference_sha256 = the approved v1.0.2 hash, k = 31, background = 'own', haplotype prefixes; `L41_INFO.json`
word numbers = the tables; no word in both tables; EVERY declared word against `marker_candidates.tsv` of the same folder, and every
word that satisfies the rule must be declared; multiplicities equal; a `panel_rule` key, when present, must name this rule.
**The rule checked is the one the L41 code declares ({definition}, differs from the wording of the request):** Gar words = status ACCEPT,
ref_in_target@Gar > 0, off_target@Gar = 0; Mac-only words = ACCEPT, ref_in_target@Gar = 0, ref_in_target@Mac > 0 (background "own": the L09
rule of the 8 cohort families). That is NOT "unique in the whole v1.0.2 genome, both haplotypes": a Gar word may occur in Mac, inside or
outside the targets, and a Mac-only word may occur elsewhere in Mac. I did not add a stricter rule (it would refuse every L41 panel and
change the L09 definition); the loader reports per panel `n_gar_words_with_Mac_occurrence`, `n_gar_words_with_Mac_offtarget`,
`n_mac_only_words_with_Mac_offtarget` in the manifest. If the stricter rule is wanted, it is one line in `load_extra_panel` + a rebuild
rule in L41: author / coordinator decision.

## 4. bed with the extra panels

`bed --panels-root PX`: per extra panel the Gar gene bodies +- 1 kb (from the gene table given at `extend`, else the span of the targets
per copy) and, when the panel's candidate words are ALL in a reference cache (L41's cache, `--extra-cache`, or the L09 cache; read-only,
nothing is scanned), every Gar occurrence +- 1 kb; else the panel is carried with gene bodies only and named in the manifest
(`extra_panels_without_candidate_word_regions`). Report: `regions_mapq_bins.per_panel.tsv` (regions and bp per panel and per component).

## 5. Parity mode of the author's route

`run --reference-root RA`: the first fish of the call is the gate fish and must have a complete full-decode store on the SAME word
list under RA (else refused). Gate per family for every family of the roles (8 cohort families + all extra panels): recovered >= 0.995
and MAPQ >= 20 share within 0.01 in each policy; **exit 7** with the names (log line, `REGION_GATE_first_fish.json`, `RESUME_mapq_bins.md`).
A family with no full-decode reference gets `NO_FULL_DECODE_REFERENCE` and blocks the gate like a failure (never silently passed).
The reference fish itself is checked when it is counted: the L09 words read out of the extended store must equal the stored cohort
arrays (exit 6). Other fish in the region route have a reference only for the L09 families: status PARTIAL_REFERENCE, loop goes on.

## 6. Tests

`cd code; $env:PYTHONDONTWRITEBYTECODE='1'; $env:TMP='D:\_tmp_kmer_engine_F-C07b'; python -B -W ignore -m unittest tests.test_fc07f_extra_panels`
Fixture: two extra panels X1 / X2 sharing 170 words, hand-made in the L41 layout; four script runs with one worker each.
- panels: merged list, roles, overlap pair X1-X2 = 170 words, flags, base folder byte-identical before / after, idempotent, refusals.
- wrong declaration, 7 cells each refused with nothing written: off-target Gar occurrence, word not accepted, rule word missing,
  multiplicity, another reference hash, another background / declared rule, declared word number; missing expected panel.
- counting: interval mode and default mode on the extended list; the L09 words equal the old script's arrays; extra words equal an
  independent count; a shared word is one count in both panels; a store of another word list refused in 3 cells.
- parity: reference fish PASS against the stored L09 arrays; gate NEG- (X2 loses half of its MAPQ < 20 records: `cmd_run` exits 7,
  `families_full_decode_required = ['X2']`, FA / FB / X1 pass); gate POS- (4 of 4 families pass); no reference -> not passed, exit 7.
- bed helpers: gene table, targets span, cached occurrences incl. a second locus, panel without cache, per-panel region count and bp.

Whole L09 suite at the end, one file at a time, final code (log `D:\_tmp_kmer_engine_F-C07b\LOG_extra_panels_full_suite_2026-12-01.txt`;
per file `LOG_extra_panels_suite_<file>.txt`): 210 tests, all pass (188 before this round + 22 new):
```
test_fc07f_extra_panels | Ran 22 tests in 206.918s | OK | wall 290 s
test_fc07e_mapq_driver | Ran 10 tests in 107.248s | OK | wall 127 s
test_fc07e_mapq_bins | Ran 13 tests in 291.442s | OK | wall 357 s
test_fc07c_fixround | Ran 18 tests in 25.845s | OK | wall 66 s
test_fc07b_gate | Ran 13 tests in 21.191s | OK | wall 61 s
test_fc07b_stream | Ran 23 tests in 57.845s | OK | wall 98 s
test_fc07b_panel | Ran 17 tests in 71.800s | OK | wall 93 s
test_fc07b_controls | Ran 5 tests in 63.274s | OK | wall 100 s
test_fc07b_depth_mechanics | Ran 7 tests in 33.082s | OK | wall 69 s
test_fc07b_depth_cells | Ran 3 tests in 97.319s | OK | wall 132 s
test_fc07b_depth | Ran 1 test in 156.899s | OK | wall 183 s
test_addendum1 | Ran 26 tests in 107.980s | OK | wall 144 s
test_nkmer | Ran 52 tests in 238.316s | OK | wall 274 s
SUITE_DONE
```
Runs of the new file: 144 s (21 of 22 passed; the 22nd was a wrong expectation of the fixture, one base of a random flank extended a
word run by chance; the fixture now fixes the flank bases; no code change) and 207 s (22 of 22). Five-minute rule: every file under
300 s of test time in this run; `test_fc07e_mapq_bins` 291 s is at the limit on this machine (process starts; 208-222 s in round 1). {machine load}

## 7. What an independent verifier should attack

1. **No real panel was loaded.** Column names and files are those of `s4_panel_extension.py` and of an L09 `marker_candidates.tsv`; the first
   `extend` on real folders is the first real test. Memory of `extend` is not measured (2.3 M base rows + candidates in chunks).
2. **The rule** (section 3): decide whether "unique in both haplotypes" is required; today Gar words with Mac occurrences are accepted and counted.
3. **Shared words double-count across panels by design**; any table that adds families must use the flags.
4. `bins` normalisation, `estimate --panels-root` and `cmd_bed` were not executed on real data (round-1 limits stand); the per-fish
   `MAPQ_BINS` table grows with the number of classes (16 -> 46 family classes).
5. The gate test runs `cmd_run` on stores that already exist (the count step is replaced by a guard that fails the test if reached):
   the WSL count with `--panels-root` was never run; its command text is tested only as text.
6. Count-step memory with a longer list is arithmetic only: about 12 MB per group and million words x 18 groups + one index per worker.
7. `reference_dir` falls back to the cohort arrays when the reference root has no store for a fish: intended for non-reference fish;
   check that the gate fish can never fall back (it is refused before the count; tested).
8. The region route still cannot use the genome-wide control set (round 1, point 5).

## 8. Open points

- The L41 panels must be built first (lane L41, memory). Until then steps E1-E6 of RESUME_STATE.md cannot start.
- Specificity rule: L09 rule as declared, or unique in both haplotypes (decision; section 3).
- Families L41 left out (its `PANEL_EXTENSION_left_out_2026-12-01.tsv`: CD276, MS4A, Ig lambda, NLR A7 / A23 / A19, C-type lectin A22 ...)
  are not in its target list: "all families" is not yet met on the panel side; `extend` takes any further panel folder as it is.
- Round-1 open points stand (A1 normalisation, counting unit, rate and memory of the interval mode, the go for WSL).
