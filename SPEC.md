# KWeave specification

Tool: KWeave = "Multi-k similarity, containment and diagnostic marker discovery". Part of the hatchery tool ecosystem
(SatChain, HOGweave, KWeave, ArchWeave, BroodLink, WeaveSuite). State of this file: branch `review-2026-12-08`,
`nkmer` 0.4.0, 8 Dec 2026. Files, columns, identifiers and coordinates: `INTERFACE.md`. How to run: `MANUAL.md`.

## 1. Purpose

KWeave measures sequences with exact k-mers ("words").

- `nkmer` (nucleotide words, k <= 32, default 31): which words mark a copy, a locus, a family or a word class of a
  reference (marker discovery, no reads); how often those words occur in the reads of a fish relative to single-copy
  control words (k-mer dosage); what state the result is in for each fish x target; where in the flanks the signal stops
  when a target is not found; how a state is shared inside a broodstock family and a pedigree component; and exports of
  all of it for association and breeding analyses.
- `aamultik` (amino-acid words, k = 2-8): similarity of proteins and domains across k, candidate ranking against
  reference pairs, six-frame search of a protein in DNA windows, one-to-one synteny support.

Limits of meaning. A k-mer score is a similarity or containment measure; it does not establish orthology. A dosage is a
ratio to control words in assembled-unit equivalents; it is **not a copy number**. A word is "found" or "not found" in a
read set; "not found" is a statement about these words in these reads, and no gain, loss or genotype is inferred.

## 2. Pipeline of `nkmer`

1. **Targets.** One table: copies with intervals (0-based, half-open) or sequences, their class, and level columns
   (coarse to fine; the finest is the copy). Controls (`SINGLE_COPY`) and NEG- words (`NEGATIVE`) are targets too.
2. **Discover** (no reads). Words of every target are counted in the reference; a word is `ACCEPT` (specific to its
   group at a level), `SHARED`, `CONTROL_OK` or rejected (off-target occurrence, exclusion set, low complexity).
   Outputs: catalogue, resolvability per level and group, separation of groups, panel version bound to the reference.
3. **Count.** Words are counted in a read set under a read policy (base quality, flags, duplicates, pairs, MAPQ
   groups). Counts are cached per source and policy.
4. **Dosage.** Count / (occurrences x control depth), control depth GC-matched from the single-copy control words.
   Estimators: `direct_q`, `assembly_ratio`, `copy_presence`, `copy_sum`; frozen panels: ratio of sums per word class
   (`panel.panel_dosage`). Mixture of copies only where the design is identifiable.
5. **Result state** per fish x target (section 3). Default since 0.4.0.
6. **Default follow-up** of rows in a trigger state (section 5), when the counting pass kept the flank words and records.
7. **CC-aware report** (section 6) and **exports** (section 7). Default since 0.4.0.
8. **Gate** C01-C19 (section 4): whether an estimate may be reported as a production estimate.

## 3. Result states

One state per fish x target, assigned by `result_state.assign_states` from the rows of `target_metrics` (frozen panel)
or `metrics_from_catalogue` (generic path). Every threshold is a field of `result_state.Params` and is written to
`RESULT_REPORT_parameters.json`.

| State | Meaning | Value in exports |
|---|---|---|
| `DOSAGE_ESTIMATED` | words counted above the NEG- floor; the estimate is not low | yes |
| `LOW_RELATIVE_TO_COHORT` | at or above 0.25 unit, under 0.25 x the cohort median of the target | yes (label kept) |
| `LOW_SIGNAL` | above the NEG- floor, under 0.25 unit | missing, reason `LOW_SIGNAL` |
| `NOT_FOUND` | summed count at or under the NEG- floor of the fish, the fish passes its checks, depth (where it exists) agrees; the row carries "dosage < x" (one-sided 95 % Poisson upper bound) | missing, reason, upper bound |
| `NOT_FOUND_JUNCTION_SUPPORTED` | `NOT_FOUND` plus words that join the two flanks of the interval, counted at the fish's control dosage | missing, reason, upper bound |
| `NOT_TESTABLE` | a word check fails, or a sample check fails on a row that would be low, or k-mer and depth disagree | missing, reason |

Rule, in order:

1. Word checks: >= 100 testable words; expected count of one unit >= 30; NEG- floor in units < 0.25. Fail -> `NOT_TESTABLE`.
2. NEG- floor = 99th percentile of the summed count of the same number of the fish's NEG- words (2,000 multinomial
   draws, seed 20261207). "At the floor" = summed count <= that value.
3. Above the floor and not low -> `DOSAGE_ESTIMATED` (sample flags are kept in the row).
4. Class-level note: a target whose cohort median is under 0.25 unit is low in the cohort as a word class. Its rows above
   the floor stay `DOSAGE_ESTIMATED` with the flag `CLASS_COHORT_MEDIAN_BELOW_LOW_CUT`; one row per class goes to the
   class notes; no per-fish LOW label and no default follow-up.
5. Sample checks on a row that would be low: control depth >= 5; the caller's checks pass; at least 5 of the other
   reference targets within 0.5-2 x their cohort median. Fail -> `NOT_TESTABLE`. An under-depth fish keeps
   `DOSAGE_ESTIMATED` with the flag `CONTROL_DEPTH_BELOW_FLOOR` on its rows that are not low.
6. Above the floor: `LOW_SIGNAL` (under 0.25 unit) or `LOW_RELATIVE_TO_COHORT`.
7. At the floor: a depth estimate above 0.25 unit -> `NOT_TESTABLE` (`KMER_AT_FLOOR_DEPTH_ABOVE_CUT`); else `NOT_FOUND`;
   with >= 10 junction words, >= 0.8 of them seen and a junction dosage >= 0.5 x control depth ->
   `NOT_FOUND_JUNCTION_SUPPORTED`.

Wording: "not found", never a statement that a sequence is missing from a genome. `NOT_FOUND` is negative evidence
only. The junction tier is the only state with positive evidence, and clipped bases of the same reads are never used
as junction words (circular).

Decisions behind the rule: KWeave-not-found-state (author, 7 Dec 2026), WL70-state-low-relative-label,
WL70-state-underdepth-fish (delegated, 7 Dec 2026).

## 4. Gate C01-C19

`nkmer control-matrix` lists the 19 controls. `gate.ControlLedger` + `gate.gate_table` give a state per control (`PASS`,
`PASS_REPORTED`, `FAIL_RULE`, `FAIL_NOT_TESTED`, `ALLOWED_NOT_TESTED`) and `call_gate`. An allow-list entry covers
`NOT_TESTED` only; a `FAIL_RULE` is never forgiven. `gate_controls.py` computes C11-C18 from stored counts and tables.

- **C11 (MAPQ side by side), default rule since 8 Dec 2026:** for k-mer rows, C11 is a run with the two columns
  "all records" (`MAPQ0_included`) and MAPQ >= 20 (`MAPQ20_or_more`). The MAPQ >= 1 column (`MAPQ0_excluded`) is
  reported when it exists and is not required. Rows of other methods (depth) need all three columns.
  `mapq_status(required=MAPQ_COLUMNS)` gives the three-column rule. Author decision WL70-Q2-C11-third-column
  ("accept the two columns for C11").
- C12: k-mer and depth rows in one table; unlike units refused; a 0 / 0 pair has no ratio and is not a run.
- C13: region-against-full parity applies to region-mode rows (decision WL70-Q3-C13-scope).
- C14: composite spike from the fish's own single-copy control counts (decision WL70-Q1). It checks the ratio-of-sums
  arithmetic; it detects an estimator bias of about 15 % or more, saturation and additive offsets; it does not detect a
  bias of 10 % or less, GC-model errors, or anything upstream of the counts.
- C15-C17: leave-copy / leave-group / leave-lineage out, reported; no pass rule (open question WL70-Q7).
- C18: recorded filters; "none applied" is a recorded state (decision WL70-Q6).
- C19: long-read check; allow-listed for fish without long reads (decision WL70-Q4a).

A result state says what the words show in a fish. The gate says whether a production estimate may be reported. They
are separate tables.

## 5. Default follow-up of low rows

Trigger: a row in `NOT_FOUND` or `LOW_SIGNAL` whose target is in a trigger state in **fewer than half** of the fish of
the table (decision KWeave-trigger-cohort-wide). With 1 or 2 fish the share rule is not evaluated and the row is
followed (`COHORT_TOO_SMALL_FOR_SHARE_RULE`). `LOW_RELATIVE_TO_COHORT` rows are not low counts and do not trigger.
Every row in a trigger state that is not followed is listed with the reason.

Steps (`followup.py`):

1. Flank tiling words: tiles of 200 bp across the target span +- 300 kb; up to 3 non-overlapping words per tile that
   occur once in the reference. A tile is covered (>= 1 word found), not covered, not testable (no word), or not
   informative (not covered in at least half of the comparison fish, i.e. the fish of the run that are not flagged).
2. Strict runs: >= 5 not-covered tiles with no covered tile between them.
3. Intervals: covered tiles inside are tolerated up to a share of 0.2 of the tiles with a decision; a run of more than
   3 covered tiles always splits; a stretch without a decision longer than 10 kb always splits.
4. Chance check: every tested tile is redrawn at the fish's own flank share of not-covered tiles (per class of 1, 2, 3
   words; 200 draws; seed 20261207). It is a floor for sampling chance under independent tiles; at a flank share under
   about 0.10 it gives no information.
5. Depth guard: flank word mean < 3 and interval < 10 kb -> `NOT_DECIDABLE_AT_DEPTH` (reported, not given to the
   junction search). `low_tested_density` (< 0.25) is a descriptive flag used in no rule.
6. Junction search on the intervals at the target: clip clusters (>= 2 reads soft-clipped >= 20 bp at one position)
   in the edge windows; a candidate counts only when its clipped bases are placed once in the assembly at the other
   edge; 22 words per junction at k = 31 (>= 5 bases of each flank; words also found in the reference are dropped).

The interval rule, the 3-tile cap and the 10-kb limit were chosen after seeing the cohort data; the depth-guard
thresholds are chosen values, not calibrated (decisions D81-flank-junction-readpass, KWeave-default-flank-junction-CC,
WL73-interval-rule-covered-tile-share, WL73-v3-interval-guards, WL73-v3-chance-method, WL73-v4-depth-guard).

The follow-up needs the counts of the tiling words and the kept records of the plan regions from the counting pass.
`report.result_report` never opens a read set; without these inputs each triggered row is listed as not followed with
the cause {missing runtime dependency}.

## 6. CC-aware report

For every flagged row (`NOT_FOUND`, `NOT_FOUND_JUNCTION_SUPPORTED`, `LOW_SIGNAL`, `LOW_RELATIVE_TO_COHORT`): broodstock
family and pedigree network component (CC) looked up in the fish table; how many tested members share the state and how
many are flagged ("FA: 3 of 4 NOT_FOUND; 3 of 4 flagged"); the members; the dosage of the family members that are not
flagged; the cohort median. Descriptive only: no inheritance and no genotype is inferred.

## 7. Exports

Every fish x feature row at every level of the run, as long TSV, matrices, VCF, feature annotation, covariates, PLINK
`.fam`, per-group summary (family, CC, population, all fish), fixed differences between groups, and set files for
aggregation tests. Missing states are missing with the reason, never 0; a dosage carries its estimator and state.
Full column lists and rules: `INTERFACE.md` section 6.

## 8. `aamultik`

Multi-k profile of a pair (k = 2-8): containment and similarity measures per k; legacy distinct-set J4 kept as a
regression-tested mode; calibration against reference pairs with family-level splits; candidate ranking with margin and
ambiguity; six-frame search; `otosynteny`: one-to-one synteny position measure with planted and NEG- controls. All
thresholds are proposals (author decisions D1-D8 open). A score alone does not establish orthology.

## 9. Controls and tests

Every analysis step has a planted POS- case and a must-fail NEG- case in `tests/` (synthetic reference, synthetic fish,
fake pedigree). Test files run one process per file, each under 5 min (`tests/run_package_tests.py`). Results of the
current state: `docs/TEST_RESULTS_2026-12-08.tsv`.

## 10. Open author questions (not decided in the code)

| Id | Question | What the code does until it is answered |
|---|---|---|
| WL70-Q5 | C12: build a new depth estimate (per-gene depth, 78 fish) for the fish and families without one? | C12 stays `FAIL_NOT_TESTED` where no depth row exists; no new estimator |
| WL70-Q7 | C15-C17: should a pass rule exist, and a copy-level catalogue for miR-430? | reported controls, no pass rule |
| WL70-Q8 | Are MAPQ >= 20 policies meant to be reportable (no POS- spike can exist for them from single-copy words)? | C14 stays `FAIL_NOT_TESTED` at MAPQ >= 20 policies |

Answered on 8 Dec 2026: WL70-Q2 (C11 with two columns, section 4).

## 11. Not in this version

(The maturity table is section 12.)

- The measurement-sensitivity and cross-information modules of the v0.2 development line (identifiability matrix,
  calibration grid, sufficiency, cross-information) are development code outside this repository: no calibration of
  record exists yet, and the specification asks that counting, identifiability and calibration be verified first.
- A packaged driver of the region-mode counting pass that feeds the follow-up (the pass that was run for the first
  cohort follow-up is lane code that calls `samtools` under WSL).
- PLINK `.bed` / `.bim` (a dosage estimate is not a biallelic genotype).

## 12. Maturity of every step, export and command

Author rule of 8 Dec 2026. Exactly one label each:

- **[TESTED]**: tests and a known-answer or POS- / NEG- control pass.
- **[EXPERIMENTAL]**: runs, but is not validated against an independent answer, or rests on chosen constants.
- **[METHOD NOT YET CORRECT]**: a known or suspected wrong method. Using it raises a run-time warning
  (`MethodNotYetCorrectWarning`, also printed to stderr).

A label describes how far the method is validated. It is not the gate state of an estimate and not a statement about a
result. One source: `nkmer/maturity.py`. Machine-readable copies: `docs/MATURITY.tsv` (written by
`nkmer_cli.py maturity --out`, compared with the code by a test), the field `maturity` per file in
`EXPORT_MANIFEST.json`, the field `maturity` per table in `RESULT_REPORT_parameters.json`, the header line
`##kweave_maturity` of the VCF, and the line `[maturity] cli:<command>: <label> ...` that every command prints.

| Item | Maturity | Basis |
|---|---|---|
| `step:discover` | [TESTED] | marker catalogue and resolvability: planted fixture with known answers (tests/test_nkmer.py) |
| `step:count_reads` | [TESTED] | exact counts against a naive counter; cache reuse (tests/test_nkmer.py, test_fc07b_stream.py) |
| `step:count_region_mode` | [METHOD NOT YET CORRECT] | region-first extraction as the read source of a DOSAGE: the region store failed the region-against-full parity rule in one of three fish (recovered share 0.986-0.989 of the spacer words, rule 0.99); use full decode for dosage |
| `step:dosage_estimators` | [TESTED] | direct_q / assembly_ratio / copy_presence / copy_sum: planted dosages within the fixture tolerances (self-test) |
| `step:dosage_mapq20_policies` | [EXPERIMENTAL] | estimates under MAPQ >= 20 policies: no POS- spike can be built for them from single-copy words (open question WL70-Q8) |
| `step:panel_dosage` | [TESTED] | frozen-panel ratio of sums under several control sets: planted tests (tests/test_fc07b_panel.py) |
| `step:result_state` | [TESTED] | planted POS- and must-fail NEG- case per state; stored cohort table reproduced row by row |
| `step:result_state_low_split_and_class_note` | [TESTED] | planted tests (tests/test_report_states.py, test_wl70_result_state.py) |
| `step:result_state_generic_catalogue_path` | [EXPERIMENTAL] | metrics_from_catalogue: tested on the synthetic fixture only; its ratio of sums is not compared with the tract-balanced estimators of estimate_dosage; thresholds were set for large panels |
| `step:followup_trigger_rule` | [TESTED] | fewer-than-half rule: planted tests, with the must-fail side |
| `step:followup_tile_profile_and_strict_runs` | [TESTED] | planted interval recovered within 400 bp; comparison-fish rule; planted tests |
| `step:followup_intervals` | [EXPERIMENTAL] | covered-tile share 0.2, 3-tile cap and 10-kb no-decision limit were chosen after seeing the cohort data; the rule does what it states (planted tests), the constants are not validated on independent data |
| `step:followup_chance_check` | [EXPERIMENTAL] | independent-tile binomial redraw: without information at a flank not-covered share under about 0.10 (the cohort depth); a floor for sampling chance, not a model of multi-tile sequence differences |
| `step:followup_depth_guard` | [EXPERIMENTAL] | flank word mean < 3 and interval < 10 kb: chosen thresholds, not calibrated |
| `step:followup_junction_tier` | [TESTED] | planted joint with reads over it gives the supported tier, breakpoints exact; must-fail cases; no real-data case has met the tier yet, and one joint is one site (sampling at low depth) |
| `step:cc_report` | [TESTED] | fake pedigree with known sharing counts; descriptive only |
| `step:gate_controls_C11_C18` | [TESTED] | planted POS- and must-fail NEG- case per control (tests/test_wl70_c11_c19.py); C14 spike sensitivity stated in the row |
| `step:gate_C15_C17_single_family` | [EXPERIMENTAL] | with a single-family catalogue these measure coverage only, not specificity; no pass rule (open question WL70-Q7) |
| `step:gate_C19_long_read_pass` | [EXPERIMENTAL] | designed with a checkpointed counter and planted resume tests; the read pass itself has not been run |
| `step:pedigree_family_cc_broodlink` | [METHOD NOT YET CORRECT] | family / CC / parent columns come from BroodLink relatedness-based family inference, which the author labelled [METHOD NOT YET CORRECT] (8 Dec 2026); every file that carries or groups by them takes this label |
| `step:dosage_policy_not_in_maturity_map` | [EXPERIMENTAL] | a policy name that is not in nkmer/maturity.py POLICY_MATURITY: how far it is validated is not stated |
| `step:dosage_policy_not_stated` | [EXPERIMENTAL] | the rows give no policy (empty / nan): the read policy behind the values is not stated, so its validation cannot be read (re-verify N12, 12 Dec 2026) |
| `step:gene_family_panel_label` | [METHOD NOT YET CORRECT] | gene_family values are panel labels (LiftOn description text), not a sequence-derived membership (MRB063 / CR-87-2); every file that carries gene_family takes this label until an id-keyed membership table is registered and given through membership.load_family_membership |
| `step:group_files_without_gate` | [EXPERIMENTAL] | no control gate table was given: group_summary / fixed_differences count values whose gate was not run (re-verify N7, 12 Dec 2026) |
| `step:gate_unbound` | [EXPERIMENTAL] | the gate table has no binding column (assembly_version / panel / run): its PASS is written `PASS_UNBOUND`; every gated file is lowered (confirmation pass N22) |
| `step:gene_family_membership_partial` | [METHOD NOT YET CORRECT] | a registered membership covers fewer copy features than the stated minimum share (`membership_min_share`, default 1.0); counts in the header and manifest (N20) |

Family membership registry (nkmer/membership.py; N16, N20, N21): a registry row gives path, md5, copy_column, family_column,
id_space, membership_basis and method_reference (path AND md5 of the table or run that produced the membership; required
for every accepted basis; the named file is opened and its md5 compared, a relative path is read beside the registry, and a
missing file, a folder or another md5 is refused: K-N16, 17 Dec 2026). A basis of label / description / name / not stated is refused. Family values that read like a
name (e.g. `aerolysin-like`) cannot be refused by their form alone, because an id can look like a word: they are counted
(`n_label_form_values`) and the count is written in the gene_family header line and the manifest. export_all reads the
registry row and the file md5 again (a frame is not trusted on its attrs), refuses a membership that matches 0 copy
features, and reports copies matched / not matched.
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
| `report_table:states` | [TESTED] | see step:result_state |
| `report_table:class_notes` | [TESTED] | see step:result_state_low_split_and_class_note |
| `report_table:summary` | [TESTED] | counts of the state table |
| `report_table:cc_report` | [TESTED] | see step:cc_report |
| `report_table:triggers` | [TESTED] | see step:followup_trigger_rule |
| `report_table:not_followed` | [TESTED] | every row in a trigger state that is not followed is listed with the reason; planted test |
| `report_table:profiles` | [TESTED] | see step:followup_tile_profile_and_strict_runs |
| `report_table:runs` | [TESTED] | see step:followup_tile_profile_and_strict_runs |
| `report_table:intervals` | [EXPERIMENTAL] | see step:followup_intervals, step:followup_chance_check, step:followup_depth_guard |
| `report_table:junction` | [TESTED] | see step:followup_junction_tier |
| `report_table:junction_words` | [TESTED] | see step:followup_junction_tier |
| `report_table:clip_clusters` | [TESTED] | see step:followup_junction_tier |
| `report_table:per_copy` | [EXPERIMENTAL] | passes the caller's per-copy rows through; the per-copy word logic of the first cohort follow-up is not packaged |
| `cli:selftest` | [TESTED] | synthetic fixture end to end |
| `cli:discover` | [TESTED] | see step:discover |
| `cli:dosage` | [TESTED] | 0.3.0 tables: see step:dosage_estimators; the default result states of this command use the generic catalogue path, which is [EXPERIMENTAL] (step:result_state_generic_catalogue_path) |
| `cli:states` | [TESTED] | see step:result_state; the follow-up tables it may write carry their own labels |
| `cli:export` | [TESTED] | see the export:* rows; the VCF and the set files are [EXPERIMENTAL] |
| `cli:profile` | [TESTED] | multi-k similarity profile: planted fixture (tests/test_nkmer.py) |
| `cli:spectrum` | [TESTED] | multiplicity spectrum: planted fixture |
| `cli:throughput` | [TESTED] | speed measurement on a synthetic sequence; thread count must not change the result (asserted) |
| `cli:settings` | [TESTED] | prints the settings block |
| `cli:cram-plan` | [TESTED] | prints the samtools command (dry mode); with --regions-bed it plans a region-mode source: see step:count_region_mode |
| `cli:control-matrix` | [TESTED] | prints the 19 controls |
| `cli:rebuild` | [TESTED] | panel rebuild on another assembly version and word-state comparison: planted tests (tests/test_fc07b_panel.py) |
| `cli:maturity` | [TESTED] | prints this table |
| `cli:crosshap` | [EXPERIMENTAL] | see section 13 |
| `step:crosshap_copy_words` | [EXPERIMENTAL] | planted fixtures (tests/test_crosshap.py); not validated against an independent answer; k and word classes are chosen settings |
| `step:crosshap_array_words` | [EXPERIMENTAL] | planted fixtures; array tables also carry step:crosshap_label_seeded_membership |
| `step:crosshap_label_seeded_membership` | [METHOD NOT YET CORRECT] | arrays = label-seeded HOGweave clusters / family units |
| `feature:aamultik_profile` | [TESTED] | multi-k pair profiles: synthetic fixture with planted lineages; legacy J4 mode regression-tested |
| `feature:aamultik_calibrate_rank` | [EXPERIMENTAL] | every threshold is a proposal (author decisions D1-D8 open); the real regression fixture is not in this repository |
| `feature:aamultik_sixframe` | [TESTED] | planted forward / reverse copies in DNA windows |
| `feature:otosynteny` | [EXPERIMENTAL] | planted fixture passes; thresholds are proposals chosen from the NEG- controls of the real pairs |

## 13. Cross-haplotype shared words (`nkmer.crosshap`, 17 Dec 2026) [EXPERIMENTAL]

KWeave stage 1b of the ObjectWeave r3 plan (spec section 5: "copy x copy and array x array cross-haplotype word
sharing, Jaccard, directional containment, specificity against both backgrounds, multiplicity and coverage, sensitivity
to k; shared family words separate from copy-specific markers; dosage distinguished from count"). Command:
`nkmer_cli.py crosshap --inputs <folder> --out <folder>`; inputs built by `pilot/crosshap_inputs_2026-12-17.py`.
The table measures shared sequence. It does not decide orthology, and the same id on both haplotypes is never evidence.

Settings, fixed on 17 Dec 2026 before any result was computed (`crosshap.SETTINGS`):

| Setting | Value | Why |
|---|---|---|
| k | 17, 21, 31, reported side by side | 17: most sensitive k at which a random word still has an expected genome occurrence < 1 per haplotype (4^17 / 2 canonical words vs about 1e9 bp); 31: KWeave default; 21 between. No "best k" is chosen on the result |
| sequence basis | `cds` (CDS segments of the model transcript; words inside each segment, none across a join); `gene_span` (copy interval, copy with a gene model); `candidate_interval` (copy interval, copy without a gene model) | `cds` and the interval bases are separate tables; the basis of each side is a column of every pair row |
| repeat | soft-masked (lower-case) bases of the reference; nothing masked; a shared word is "in repeat" when it lies in soft-masked sequence in at least one occurrence in either unit | report how much of the sharing falls in repeats |
| word classes (exclusive, never summed) | family: in >= 2 copies of the run at >= 2 genomic positions on at least one haplotype; specific: not family, and on both haplotypes every background occurrence lies in one copy of the pair; other: the rest | family vs copy-specific markers |
| background | the whole haplotype genome (`_bg_genome`, contigs C_gar_* / C_mac_* of fClaHyb v1.0.2 GarMac); without a reference the copies of the run (`_bg_panel`) | named in every column and header |
| background count cap | 255 (a word at the cap is never specific) | memory |
| best partner | largest Jaccard of distinct words, ties kept; reciprocal best = each in the other's best set. Given three times: all words (no suffix), `_nonrepeat` (Jaccard of the words without a soft-masked occurrence in the unit) and `_specific` (number of shared specific words). A unit without such words is NOT_TESTABLE for that word set, with the reason, and has no best partner | on all words most sharing is repeat sequence (r1, gene_span k 31: 78 %); count for specific words because each belongs to one copy per haplotype |
| counterpart of a copy in an array | (a) its best partner (any tie) is a member; (b) it shares >= 1 specific word with a member | both reported |
| bp coverage of a pair | computed for best partners (<= 10 tied partners per copy) and anchor pairs; else "not computed" | cost |
| output-size rule | all copy pairs with >= 1 shared word, unless more than 2,000,000 for one (k, basis): then pairs whose shared words are all in repeat and none specific are counted per copy, not written | 500 MB output limit |
| NEG-2 | every copy shuffled within itself keeping its dinucleotide counts (Euler-path shuffle), seed 20261217; panel background | chance sharing per k |
| NEG-1 rule | of the reciprocal best array pairs with known labels, at most 5 % may join two arrays without a family label in common; per word set | the question the array table is used for; usual error rate, set before r2 |
| NEG-2 rule | copy pairs with >= 1 shared word, shuffled / real, at most 5 % | decoy rule, usual error rate, set before r2 (the r1 numbers were known; no other value tried) |
| cases | TRIM, CTL, GFC139 shown; NLR (GFC012) computed in the same run, written to `heldout_NLR/`, opened only after the settings were committed | no tuning |
| shards / scan groups / scan threads / dense switch / spill | 32 / 2 / 3 / 4096 cells / windows written once per (k, basis) to a temporary folder: memory and speed only; numbers do not depend on them (tested). Changed from 8 shards and an unthreaded scan during the first k = 31 run (peak memory 1.97 GB, then 1.63 GB while the pair table was built; pair table now written in chunks) | |

Copies and arrays: the members of the 586 Cluster Cards r3 catalogue clusters and of the 81 HOGweave family-unit clusters
(both label-seeded: array tables are [METHOD NOT YET CORRECT], key `step:crosshap_label_seeded_membership`), plus the
placed CopyWeave r3 anchor ends (E1, E2). All cluster pairs across haplotypes are measured; the 305 catalogue pairs (+ 35
family-unit pairs) are a tag column and never restrict discovery. Controls: POS+ = CopyWeave accepted flank anchor pairs
as reciprocal best copies (denominator: testable pairs); NEG-1 = array pairs of different catalogue families in
which no member copy of either array carries a family label of the other (labels define the control set only); pairs with a
label in common through member copies are reported apart as mixed-label pairs, held-out arrays are left out; NEG-2 above. States: `NOT_TESTABLE` (reason: no sequence, shorter than k, no window of k
A/C/G/T), `NOT_FOUND` (testable, no shared word with any copy / array of the other haplotype in the run),
`SHARED_WORDS_FOUND`. An array pair in which one array has no testable copy is `NOT_TESTABLE`: its measures are NA, never 0;
the k-sensitivity table gives state and reason per k. Array-level rows carry `array_membership_basis = label_seeded [METHOD
NOT YET CORRECT]`. Every header names the code commit and the state of the tree; a run from a tree that is not clean is
refused unless `--allow-dirty` is given (written into the header). `--derive-from <run>` makes the tables of a finished run
again from its stored counts, without a genome scan, with the same functions (tested: same tables). Counts are sequence counts of the assembly, not dosage and not copy number.
