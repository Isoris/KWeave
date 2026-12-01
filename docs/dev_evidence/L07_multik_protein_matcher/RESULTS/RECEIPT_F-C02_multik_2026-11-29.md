# Acceptance receipt F-C02: multi-k amino-acid protein / domain matcher (2026-11-29)

**Status: IMPLEMENTED_TESTED** (library + CLI + 70 unit tests + 24-control self-test, all passing, on fixtures only).
No production run was made and no analysis table was produced. Whether multi-k improves matching on real proteins is **not tested**: that needs an independent reference set (decision D2).

Lane: `F:\data\_WL_GFC_SD_closure_2026-11-29\L07_multik_protein_matcher\` (PROMPT.md, INPUTS.md, SOURCES\ with the spec copies, code\, RESULTS\ = this receipt). LEDGER row L07 appended. No git repository here, so no commit or diff: the files below are the delivery.

## 1. Existing code found: reuse versus change

| existing code (not edited) | what it computes | in this library |
|---|---|---|
| `...\_orthogroup_pairs_divergence_2026-10-29\code\s1_pairs_identity_jaccard.py` (`kmers`, `jaccard4`) | manuscript J4 = unweighted set Jaccard of distinct 4-mers (M136) | frozen verbatim as mode `legacy_j4_distinct_set`; regression-tested against the live file and against 12 stored values of the table of record (exact equality) |
| `...\W40b_kmer_jaccard_identity\code\common.py` (`measures`, `lowcomp_fraction`, `redundancy`) | set J, multiset J, containment of the smaller set, k = 2-6; low-complexity and repeat proxies | `measures` frozen as `legacy_w40b_measures`; the two flag definitions reused (vectorised, tested equal) |
| `...\_domain_architecture_capsule_2026-10-30\code\common.py` (`kmer_counts`, `kmer_metrics`), called by `c06_within_domain.py` | weighted 4-mer Jaccard (sum min / sum max), windows of the 20 standard residues only | frozen as `legacy_weighted_jaccard_c06`. This is the only weighted 4-mer score I found; I take it as the spec's "legacy weighted score" (D1) |
| `...\_hemizygous_arrays_2026-10-30\code\h08_genome_check.py` (M084; reused by W38 / M131) | six-frame translation + exact 4-mer hits with a diagonal rule, protein coverage | **not reimplemented, not replaced**. New six-frame module gives raw containment without the diagonal rule (a different number, different column). Translation tested equal to h08 |
| `...\E4_Ks_dNdS\e4_04_paralog_kaks.py` | closest paralogue by the same set J4 | covered by `legacy_j4_distinct_set` |

New (did not exist): sparse exact k = 2-8 engine, directional containment, NA rule, pair flags, family splits, stratified reference with back-off, joint covariance-aware score, candidate ranking with margin and ambiguity, benchmark with stop rule, six-frame candidate rows, CLI.

Designed differences from the legacy functions, each asserted in a test: the new engine skips windows with non-standard residues and returns NA when a side has no valid window; the legacy set mode keeps such windows and returns 0 for a protein shorter than k. On standard sequences at least k long, new `jaccard_set_k4` = legacy J4 and new `jaccard_multiset_k4` = legacy weighted J4.

## 2. Source files (`code\`, 293 KB in total)

- `multik.py`: CLI.
- `aamultik\settings.py` (the one settings block: 3 precedents, the rest proposals), `profiles.py` (engine, measures, flags), `legacy.py` (frozen legacy modes + live-source loader), `calibrate.py` (splits, strata, joint score, ranking, benchmark, stop rule), `sixframe.py`, `pipeline.py` (tables, manifest), `fixture.py`, `selftest.py`, `rng.py` (portable SplitMix64), `__init__.py` (function API).
- `tests\test_profiles.py`, `test_legacy_regression.py`, `test_calibration.py`, `test_sixframe.py`, `test_cli_and_fixture.py`.
- `fixture\`: 6 synthetic fixture files, `EXPECTED_selftest.json`, `real_1to1_regression.faa` + `_pairs.tsv`.
- `tools\build_real_regression_fixture.py`: the only script that reads project data.

## 3. Executable examples

```
cd F:\data\_WL_GFC_SD_closure_2026-11-29\L07_multik_protein_matcher\code
python multik.py                                   # no argument = self-test on the fixture
python multik.py profile   --fasta A.faa B.faa --pairs pairs.tsv --out D:\somewhere
python multik.py legacy-j4 --fasta A.faa B.faa --pairs pairs.tsv --out ...     # set J4 only
python multik.py calibrate --fasta ... --reference-pairs ref.tsv --out REF
python multik.py rank      --fasta ... --candidates cand.tsv --reference REF --out ...
python multik.py sixframe  --queries q.faa --dna windows.fa --out ...
python -m unittest discover -s tests -v
```
Arguments resolve as: command line > `multik_paths.json` (or `--paths`) > fixture; each resolved path and its origin is printed; a mix of user and fixture inputs stops with an error; a fixture run is stamped `input_kind: fixture` in its manifest. `--set key=value` overrides a setting.

API for the graph worker (L08), stable names, records tagged `aamultik-schema-1`:
```python
import sys; sys.path.insert(0, r"F:\data\_WL_GFC_SD_closure_2026-11-29\L07_multik_protein_matcher\code")
import aamultik
rec = aamultik.pair_similarity(seq_a, seq_b)                 # flat dict: lengths, flags, <measure>_k<k>, legacy values
tab = aamultik.score_pairs({"a": seq_a, "b": seq_b}, [("a", "b")])   # one row per pair, 85 columns
j4  = aamultik.legacy_j4_distinct_set(seq_a, seq_b)          # the one-to-one measure, unchanged
```
Ran as written on a 70-aa protein against its first 33 residues: flags `SHORT_SEQUENCE;LENGTH_RATIO_LOW;FEW_WINDOWS_AT_K5_6_7_8`, set J4 0.4478, C4(full->half) 0.4478, C4(half->full) 1.0. An edge built from these values is a similarity edge, not an orthology edge.

## 4. Fixtures and expected result

**Synthetic fixture** (deterministic, seed 20261129, no project sequence): 24 invented families, two paralogue lineages x two "haplotypes", with domains; 325 reference pairs labelled POS- / NEG- (orthologue, domain, truncated copy, wrong paralogue, shared domain in another architecture, shuffled partner, length-matched unrelated); 2 families with a recent duplicate and 2 with identical copies; 3 with a low-complexity run; six-frame windows with a forward copy, a reverse copy, a frameshift, an internal stop, a random window and a shuffled decoy query. Families split 12 / 6 / 6 (calibration / tuning / test).

**Real regression fixture**: 12 of the 17,614 one-to-one pairs (24 proteins), with their stored `jaccard4`. Used only to show that the legacy mode reproduces the table of record. This is the one place where project data were read (pairs table + the two proteomes).

Expected fixture result (frozen in `EXPECTED_selftest.json`; fixture values, not findings): calibration medians at k = 4, multiset Jaccard: POS-orthologue 0.511, wrong paralogue 0.066, NEG-shuffled 0.002; held-out top-1 accuracy 11 of 12 queries for all five scores (the miss is an identical-copy tie, reported as AMBIGUOUS_TIE), gain of every multi-k score over legacy J4 = 0, so the stop rule returns **KEEP_LEGACY_4MER_PRIMARY**.

## 5. Passing test output (pasted)

`python multik.py`:
```
aamultik self-test on the SYNTHETIC FIXTURE (not a production result)
  [pass] POS-legacy-J4-distinct-set-equals-sparse-set-Jaccard-k4  --  325 fixture pairs, max abs difference 0.0e+00
  [pass] POS-legacy-weighted-J4-equals-sparse-multiset-Jaccard-k4  --  max abs difference 0.0e+00
  [pass] POS-set-and-multiset-Jaccard-are-separate-outputs  --  86 of 325 pairs differ at k = 4
  [pass] POS-legacy-J4-reproduces-stored-values-of-record  --  12 frozen real pairs, max abs difference 0.0e+00
  [pass] POS-family-splits-have-no-leakage  --  24 families, each in one split
  [pass] NEG-cross-split-pair-set-aside  --  1 pair(s) marked CROSS_SPLIT and unused
  [pass] POS-orthologue-above-NEG-shuffled-at-k4  --  POS-orthologue min 0.132, NEG-shuffled max 0.011
  [pass] NEG-matched-negatives-near-zero-at-k5-to-k8  --  largest multiset Jaccard among NEG pairs without a low-complexity flag: 0.0046
  [pass] NEG-k2-is-not-near-zero-for-shuffled-pairs  --  NEG-shuffled median multiset Jaccard at k = 2: 0.299 (k = 2 alone cannot separate)
  [pass] POS-truncated-copy-directional-containment  --  6 pairs; C4(half->full) - C4(full->half) min 0.222; all flagged LENGTH_RATIO_LOW
  [pass] NEG-shared-domain-architecture-below-its-orthologue  --  6 chimera pairs, each below the same query's POS-orthologue at k = 4
  [pass] POS-planted-low-complexity-run-is-flagged  --  6 of 6 protein pairs of the 3 planted families flagged on both sides; 0 other protein pairs flagged
  [pass] NEG-identical-copies-give-AMBIGUOUS_TIE-not-a-forced-choice  --  20 method x query cases, all AMBIGUOUS_TIE
  [pass] POS-planted-counterpart-ranked-first-standard-families-legacy-J4  --  40 of 40 queries
  [pass] POS-planted-counterpart-ranked-first-standard-families-multik  --  40 of 40 queries
  [pass] NEG-unrelated-candidate-never-ranked-first  --  240 unrelated candidate rows, none at rank 1
  [pass] POS-stop-rule-returns-a-decision  --  KEEP_LEGACY_4MER_PRIMARY
  [pass] POS-forward-six-frame-copy-found-on-planted-strand  --  segment +2:544-1240, planted +:601-1141, C4(query->segment) 0.780
  [pass] POS-reverse-six-frame-copy-found-on-planted-strand  --  segment -2:801-1497, planted -:900-1440, C4(query->segment) 0.780
  [pass] POS-frameshift-broken-ORF-kept-by-ALL_FRAMES  --  ALL_FRAMES C4 0.757 (intact 0.780), best single segment 0.384
  [pass] POS-internal-stop-broken-ORF-kept-by-ALL_FRAMES  --  ALL_FRAMES C4 0.757 (intact 0.780), best single segment 0.384
  [pass] NEG-random-window-six-frame-no-copy  --  ALL_FRAMES C4 0.028 (chance floor; intact copy 0.780), C6 0.000, best segment C4 0.011
  [pass] NEG-shuffled-decoy-query-six-frame-no-copy  --  ALL_FRAMES C4 0.062 (chance floor; intact copy 0.780), C6 0.000, best segment C4 0.011
  [pass] POS-fixture-summary-equals-frozen-expected-values  --  EXPECTED_selftest.json
  fixture benchmark decision: KEEP_LEGACY_4MER_PRIMARY
SELFTEST PASSED: 24 of 24 controls passed
```
`python -W error::ResourceWarning -m unittest discover -s tests -v` (last lines; none skipped, the live legacy scripts were reachable):
```
test_equal_to_the_live_h08_translation (test_sixframe.Translation.test_equal_to_the_live_h08_translation)
the existing six-frame search (h08_genome_check.py, reused by W38) translates the same way ... ok
test_known_codons (test_sixframe.Translation.test_known_codons) ... ok
test_reverse_complement (test_sixframe.Translation.test_reverse_complement) ... ok
----------------------------------------------------------------------
Ran 70 tests in 95.511s

OK
```
What the 70 tests cover: hand-calculated counts and measures; NA (not 0) for short or all-ambiguous input; skipped windows counted; k = 8 codes without collision; truncation and domain-in-multidomain asymmetry; reversed protein is a different sequence (no reverse-complement form for proteins); frozen legacy functions = live scripts (s1, W40b, c06); stored J4 reproduced; set score not replaced by the weighted one; family splits deterministic, leakage detected, cross-split pair set aside; back-off and UNCALIBRATED; covariance used, NA dimensions dropped, singular reference regularised; tie / margin / single / not-scored rules; stop rule keeps the 4-mer with no gain or a gain inside the interval, and reports a planted gain; threshold from tuning only; six-frame coordinates on both strands, broken ORFs, decoys; CLI schema, argument resolution, user / fixture mixing refused, two runs byte-identical.

## 6. Output schema (TSV, `NA` = not assessable, never 0)

- `pair_profiles.tsv` (one row per pair and k): pair_id, seq_a, seq_b, family, seq_type, k, len_a, len_b, length_ratio, windows / valid / skipped / distinct for a and b, shared_distinct, sum_min, sum_max, jaccard_set, jaccard_multiset, containment_a_in_b, containment_b_in_a, containment_set_a_in_b, containment_set_b_in_a, k_status, lowcomp_a, lowcomp_b, flags.
- `pair_summary.tsv` (one row per pair): input columns + lengths, flags, stratum, `legacy_j4_distinct_set`, `legacy_j4_weighted_c06`, every `<measure>_k<k>`.
- `reference_pairs.tsv` (label, label_class POS / NEG / HARD, evidence, split, stratum), `reference_vectors.tsv` (joint vectors), `reference_profiles.tsv` (n, p05, p25, median, p75, p95 per stratum level x class x measure x k, `usable`), `family_splits.tsv`.
- `candidate_rankings.tsv`: method, query_id, candidate_id, rank, score, margin_to_next, ambiguity, n_candidates, share_pos, share_neg, share_hard, stratum, stratum_used, backoff_level, calibration, contrast_used, rank_stratum_used, n_pos, n_neg, n_hard, n_dims, family, split, is_true, flags.
- `benchmark_comparison.tsv` (method, task, metric, value, ci_low, ci_high, n, split, note; last row = decision), `changed_matches.tsv`, `sixframe_candidates.tsv` (segment rows + one ALL_FRAMES row per query and window), `run_manifest_<command>.json` (settings, input and output sha256, input_kind).
- Not delivered: the supplementary figure of the spec (it needs real results).

## 7. Known limitations

1. The joint score is a Gaussian log-likelihood ratio: it is not monotone in similarity. During development it ranked an unrelated candidate above a very divergent true pair in one fixture family; that family was a fixture error and was corrected, but the property is real.
2. `share_*` values are computed on the reference pairs themselves (in-sample), so they are slightly optimistic.
3. Strata use length, length ratio, low complexity and sequence type. Divergence / alignment identity is not computed here (no aligner call); composition beyond the low-complexity flag is not a stratum.
4. Splits follow the family labels given. Merging overlapping families before the split is left to the input table.
5. Six-frame: the pooled ALL_FRAMES containment at k = 4 has a chance floor that grows with window size (0.03-0.06 on the 2.4-kb fixture windows; k = 6 gave 0). No calibration exists for six-frame rows; they are raw measures.
6. The low-complexity flag is the W40b entropy proxy, not SEG; it also fires on some short domains by chance.
7. The frozen legacy modes are pure Python (about 4 ms per pair for the c06 one); the sparse engine is vectorised.
8. Nothing was run on the 17,614 pairs or on any catalogue; no changed-assignment list exists for real data.

## 8. Dependencies

Python 3.11, numpy 2.3.4, pandas 2.3.3. No scipy, edlib, Biopython or WSL needed by the library. One test imports `h08_genome_check.py`, which needs Biopython (installed; the test skips otherwise). Regression tests against live legacy scripts skip when F: is not reachable.

## 9. Open decisions for the author

- **D1** Is the capsule `kmer_metrics` weighted Jaccard (sum min / sum max) the "original weighted 4-mer score" of the spec? I found no other. The discussion's "31,487 domain pairs, median 0.873" was not checked against a table.
- **D2** Reference truth set: which independently established pairs form POS / NEG / HARD for real data (synteny-supported one-to-one pairs, curated paralogues, Pfam domain pairs)? Without it nothing can be calibrated or benchmarked.
- **D3** Proposals in the settings block to accept or change: NA below 1 valid window; low-complexity flag at 20%; length-ratio flag at 0.80; short-sequence flag at 50 aa; length bins 100 / 300; minimum 20 reference pairs per stratum; splits 50 / 25 / 25; covariance shrinkage 0.10 and variance floor 0.001; ambiguity margins 0.02 (Jaccard) and 2.0 (log ratio); six-frame minimum 30 aa.
- **D4** Which multi-k score goes forward, if any: mean multiset Jaccard, joint profile, or joint profile + containment. On the fixture none beats J4.
- **D5** Stop rule as coded: multi-k replaces nothing unless its top-1 gain interval (family bootstrap) excludes 0. Accept, or name another primary metric.
- **D6** Six-frame route: keep these rows as a separate single-route measure beside the h08 diagonal coverage, or drop them.
- **D7** Should L08 consume `pair_similarity` now (raw measures only), or wait for D2?
- **D8** REPORT_GFC_code_review notes that the W40b report text and its tables disagree on two numbers; the M136 card quotes the text version. Not touched here.

A score, a percentile or a rank from this library does not establish orthology.

---

# Addendum 1: one-to-one microsynteny validation (2026-11-29)

**Said plainly first:** in the first delivery above I had read the addendum of spec 08 v1.1 (it is in the file I read), and I implemented none of it. I treated it as belonging to dispatch item F-C10. That was wrong for this lane; it is done here.

**Status: IMPLEMENTED, TESTED on a planted fixture, and RUN on all 17,614 pairs** (existing tables only; no alignment, no tree, no OrthoFinder). "VALIDATED" below means: computed on the real pairs and checked against NEG- / POS- controls or against the original result. It does not mean reviewed by the author. The multi-k benchmark was not rerun. No original table was modified.

Code: `code\otosynteny\` + CLI `code\oto.py`. Results: `RESULTS\otosynteny_2026-11-29\` (R). Resume notes: `RESUME_STATE.md`.

## A1. Status per item

| item | status | function (code\otosynteny) | test (tests\test_otosynteny.py) | result file (R, suffix _2026-11-29) |
|---|---|---|---|---|
| OTO.I001 reproduce original J4 | VALIDATED: 17,614 of 17,614 equal, max difference 0 | `real.reproduce_j4`, `postprocess.run` | aamultik `test_legacy_j4_reproduces_stored_jaccard4` | `OTO_run_status.json` (key I001_exact) |
| I002 preserve the 17,614 pair ids | VALIDATED: same ids, same order (asserted) | `run_real.run` | `test_every_pair_kept_with_its_identifier` | `OTO_pairs_microsynteny.tsv.gz` |
| I003 join RBH | VALIDATED: 21,128 RBH pairs; 17,526 of the 17,614 (as the original) | `real.rbh_pairs` (function `best` of the live s4 script) | none of its own | column `rbh` |
| I004 GENESPACE / anchors | GENESPACE VALIDATED (16,558 pairs are syntenic hits, 16,444 anchors). **DNA anchors BLOCKED**: no genome-wide per-gene DNA anchor table found | `real.genespace` | none of its own | columns `gs_*` |
| I005 neighbours +-3 / 5 / 10 | VALIDATED | `core.Genome.window`, `core.measure` | `test_POS_collinear_block`, `test_chromosome_end` | columns `*_W3`, `*_W5`, `*_W10` |
| I006 shared neighbours | VALIDATED | `core.measure` (`shared`, `shared_frac_a/b`, `shared_frac`) | `test_NEG_translocated_gene...`, `test_genes_without_partner...` | same |
| I007 gene order | VALIDATED | `core.measure` (`order_chain`, `order_frac`), `core.lis_length` | `test_order_and_content_are_separate`, `test_lis` | same; `OTO_order_orientation_of_core.tsv` |
| I008 relative orientation | VALIDATED | `core.measure` (`orient_agree_direction`, `orient_agree_focal`) | `test_orientation_is_separate_from_order` | same |
| I009 reversed blocks | VALIDATED | `block_direction`; `postprocess.run` | `test_POS_inverted_block_is_conserved_order_in_reverse` | `OTO_block_direction_vs_chromosome_pair.tsv` |
| I010 thresholds from controls | VALIDATED; thresholds are proposals | `analysis.controls`, `analysis.calibrate_all`, `core.calibrate` | `test_threshold_comes_from_the_controls`, `test_calibrate_by_hand`, `test_NEG_controls_lose_support_POS_keep_it` | `OTO_threshold_scan_controls.tsv`, `OTO_control_summary.tsv`, `OTO_control_observations_frequency.tsv` |
| I011 supported core | VALIDATED | `analysis.add_classes`, `class_counts` | `test_class_counts_carry_both_denominators`, `test_too_few_partnered_neighbours...` | `OTO_core_counts.tsv`, `OTO_edge_flags_by_class.tsv` |
| I012 RBH x microsynteny | VALIDATED | `run_real.run` | none of its own | `OTO_rbh_genespace_intersection.tsv` |
| I013 support by quintile | VALIDATED | `run_real.run` | none of its own | `OTO_support_by_divergence_quintile.tsv` |
| I014 divergence on the core | VALIDATED | `real.divergence_summary` | none of its own | `OTO_divergence_summary_core.tsv` |
| I015 Pfam enrichment on the core | VALIDATED: full set first reproduced with the original functions (23 / 42 families, identical to the stored files) | `real.Enrichment` (`load`, `bh`, `quintiles`, `enrich` of the live s3 script) | none of its own (the reproduction is the check) | `OTO_pfam_enrichment_core_summary.tsv`, `_significant.tsv` |
| I016 figure + source data | DONE, looked at | `figure.make` | none | `FIG_OTO_one_to_one_microsynteny.png` / `.pdf`, `..._source_data.tsv` |

Gene set: the OrthoFinder input proteomes the pairs were defined on (`orthofinder_inputs_v5_noX`: 24,074 Gar and 22,997 Mac genes, one representative protein per LiftOn gene), placed with the LiftOn GFFs. Rank = order among these genes on the chromosome.

## A2. Commands and measured times

```
cd F:\data\_WL_GFC_SD_closure_2026-11-29\L07_multik_protein_matcher\code
python oto.py                               # self-test on the planted fixture, about 3 s
python -m unittest tests.test_otosynteny    # 26 tests, 7-18 s
python oto.py real                          # the 17,614 pairs + controls: 9 min 35 s
python oto.py post                          # exact J4 check, direction relative to the chromosome pair: about 30 s
python oto.py figure                        # about 15 s
```
The real run is a per-pair Python loop (about 630,000 window evaluations with the controls). It meets the 20-minute aim but is not vectorised per chromosome; that speed-up is open.

## A3. Test output (pasted)

```
otosynteny self-test on the planted fixture (not a production result)
  [pass] POS-collinear-block: all 6 neighbours shared, forward, order and orientation kept
  [pass] POS-inverted-block: all 6 shared, direction reversed, order kept in reverse, strands as an inversion predicts, class supported
  [pass] NEG-translocated-gene: 0 shared neighbours, discordant, non-corresponding chromosome flagged
  [pass] chromosome end: window cut and flagged, the 3 existing neighbours shared
  [pass] tandem array among neighbours: 3 genes without partner leave the denominator, tandem flag raised
  [pass] too few partnered neighbours: unresolved, never discordant
  [pass] assembly gap and excluded interval flagged
  [pass] POS-long-block-anchor keeps full support (mean shared 6)
  [pass] NEG-mismatched-other-chromosome: almost no shared neighbour (mean < 0.1)
  [pass] NEG-shifted-k20 and NEG-permuted-gene-order lose support
  [pass] thresholds chosen from the controls for every window
SELFTEST PASSED: 11 of 11 controls passed
```
Whole suite, `python -m unittest discover -s tests` (all six files, aamultik + otosynteny): `Ran 96 tests in 436.383s  OK`. That run shared the machine with other jobs; the same aamultik files took 95 s earlier. Per file, measured alone: otosynteny 18 s, profiles 0.5 s, legacy regression 5 s, six-frame 14 s. The two files that start subprocesses (calibration, CLI) were not timed alone after the addendum; together they are the rest of the total, so each is under 5 minutes only if the machine is not loaded as it was.

## A4. Results on the 17,614 pairs (two significant digits here; full precision in the tables)

**Controls and thresholds (proposals).** The threshold on shared_frac is the smallest value at which at most 1% of pooled NEG- pairs are called supported. A supported pair also needs at least 2 shared neighbours.

| window | threshold | NEG- pooled called supported | POS- (anchors of GENESPACE blocks with >= 50 anchors) called supported |
|---|---|---|---|
| +-3 | 0.05 | 0.19% (191 of 99,058) | 99.9% (16,165 of 16,180) |
| +-5 | 0.05 | 0.48% (405 of 85,034) | 99.9% (16,283 of 16,296) |
| +-10 | 0.20 | 0.94% (652 of 69,434) | 100% (16,350 of 16,356) |

**Microsynteny-supported core.**

| window | supported | discordant | unresolved | supported, of all 17,614 | supported, of assessable |
|---|---|---|---|---|---|
| +-3 | 17,310 | 42 | 262 | 98% | 99.8% (of 17,352) |
| +-5 | 17,460 | 42 | 112 | 99% | 99.8% (of 17,502) |
| +-10 | 17,547 | 41 | 26 | 99.6% | 99.8% (of 17,588) |

Without the pairs flagged for the excluded assembly intervals (focal gene or window): 17,309 of 17,604; 17,458 of 17,602; 17,536 of 17,595. Supported in all three windows: 17,309. Discordant in all three: 18. Stricter thresholds for sensitivity: at shared_frac >= 0.5, 17,285 / 17,427 / 17,505 supported; at >= 0.8, 16,301 / 16,550 / 16,670.

**RBH x microsynteny.** Supported and RBH: 17,254 / 17,398 / 17,479 (windows 3 / 5 / 10). Of the 88 pairs that are not RBH, 56 / 62 / 68 are supported. Discordant pairs at +-5: 28 RBH, 14 not.

**Order and orientation, each measured on its own (supported pairs, +-3 / +-5 / +-10).** Gene order fully collinear, forward or reversed: 99% / 98% / 95%. Strand of every shared neighbour as the block direction predicts: 99.5% / 99% / 98%. Focal pair at the matching position: 99% in all three. Block running opposite to its chromosome pair (local inversion candidate, counted as conserved order): 1.9% / 1.8% / 1.7%. Raw "reversed" is 67% only because many Mac chromosomes are assembled on the other strand, so direction is reported relative to the chromosome pair.

**Support across the five identity quintiles (original membership, +-5).** Q1 99.8%, Q2 99.8%, Q3 99.5%, Q4 99.2%, Q5 98.6% of pairs (3,272 / 3,270 / 3,262 / 3,250 / 3,233 of about 3,279 each); of assessable pairs 100% to 99.6%. The 1,221 pairs without a quintile: 96%. The 4-mer Jaccard quintiles give the same picture (Q5 98.5%). Which of the two the manuscript calls "divergence quintiles" I did not check in the manuscript; both are in the table.

**Divergence on the core.** Full set: median identity 0.9621, median J4 0.7778, Spearman 0.9718. Core at +-5: 0.9623, 0.7792, 0.9717. The 42 discordant pairs at +-5 have median identity 0.71.

**Pfam enrichment on the core (identity quintiles, original membership).** Families significant in the full set that stay significant: Q5 20 of 23 (+-3), 21 of 23 (+-5), 23 of 23 (+-10); Q1 38 of 42, 40 of 42, 42 of 42. Lost and gained families are named in the summary table. Re-ranked quintiles are in the same table under their own label.

**Earlier measure.** All 17,460 pairs supported here at +-5 are also supported by the earlier s7 rule behind "99.8%"; 19 pairs that s7 supports are discordant here and 98 are unresolved.

## A5. Blocked, limits

- **Blocked:** DNA-based anchors (part of I004). GENESPACE is a second synteny method on the same LiftOn gene models, not evidence independent of the annotation; the neighbours are also defined by the same orthogroup catalogue.
- **A shift inside the window is not detected.** With the partner replaced by the adjacent gene, 99% (+-3) to 99.8% (+-10) of pairs are still called supported; with a shift of 5 genes, 72% / 95% / 99.7%. Content places a pair in its neighbourhood, not at its exact position. The side measure sees shifts of 2 or more genes (8% to 13% keep a perfect side score) but not a swap of adjacent genes.
- The thresholds are permissive because the genomes are large and NEG- pairs share almost nothing; the class is close to "at least 2 shared neighbours".
- Unsupported does not mean wrong orthology; no pair was relabelled.
- The run tables were written before the pairs file was read with exact float parsing; this only affected the count printed for I001 in the run log (15,584 equal, largest difference 1.1e-16). The exact check is `I001_exact`.
- Items I003, I004, I012 to I015 have no unit test of their own; they are joins and summaries checked by reproducing original counts.
- The figure palette (Okabe-Ito) was not run through the palette validator (no Node on this machine).

## A6. Open decisions for the author

- **D9** Thresholds: accept 0.05 / 0.05 / 0.20 with at least 2 shared neighbours, or take a stricter rule (0.5 or 0.8, counts above), or add order / position to the core definition.
- **D10** Which window is the headline (+-5 as in the discussion?).
- **D11** POS- definition: GENESPACE blocks with at least 50 anchors; minimum of 2 partnered neighbours for "assessable"; 5% rule for corresponding chromosomes.
- **D12** Which quintile measure the manuscript sentence uses (identity or J4).
- **D13** Whether a DNA anchor table should be built (new work) to make I004 independent of the gene models.
- **D14** The 18 pairs discordant in all windows and the 42 at +-5: list is in the per-pair table (`class_W*`); inspect or leave.

---

# Addendum 2: speed, test budget, position-aware validation (2026-11-29, evening)

Follows the coordinator's three follow-ups and the author decisions in `D:\_APPENDUM_raw_spec_recovery_2026-11-29\AUTHOR_DECISIONS_EVENING_2026-11-29.md` (part 1.1, list B). Decided there and applied: window +-5 primary, +-3 and +-10 sensitivity; identity quintiles primary, Jaccard complementary; threshold sensitivity reported with 0.8; no gene trees; no DNA-anchor pipeline. The neighbourhood-support results of Addendum 1 are unchanged (the per-pair table is byte-identical).

## B1. Status per item

| item | status | function (code\otosynteny) | test | result file (R) |
|---|---|---|---|---|
| OTO.I017 position-aware measure | VALIDATED on the real pairs | `core.measure`, `fast.measure_many` (pos_inside_interval, pos_offset, imm_agree / imm_n, pos_one_sided, pos_other_at_predicted, adjacent_tandem); `core.classify_position4` | `tests\test_otosynteny_position_fast.py`, class Position (7 tests) | `OTO_pairs_position_2026-11-29.tsv.gz` |
| I018 its controls | VALIDATED | `analysis.controls`, `run_real.run` | `test_controls_shifted_1_2_3_5_are_rejected_POS_kept`; `test_POS_insertion_deletion_and_rearrangement_stay_position_supported` | `OTO_position_controls_2026-11-29.tsv` |
| I019 classes per window | VALIDATED | `analysis.add_position_classes`, `run_real.run` | `test_position_class_follows_and_never_replaces_the_neighbourhood_class` | `OTO_position_core_counts_2026-11-29.tsv` |
| I020 threshold sensitivity incl. 0.8 | VALIDATED | `run_real.run` | none of its own | `OTO_threshold_sensitivity_2026-11-29.tsv` |
| I021 divergence + Pfam on the position core | VALIDATED (same s1 statistics, same s3 functions) | `real.divergence_summary`, `real.Enrichment`, `postprocess.run` | none of its own | `OTO_divergence_summary_core`, `OTO_pfam_enrichment_core_summary` (pair_set = position-supported core), `OTO_position_support_by_divergence_quintile` |
| I022 vectorised = reference | VALIDATED: fixture tables identical; real per-pair table byte-identical to the loop version (9,824,597 bytes uncompressed, sha256 1f55b900102fb2e1...) | `fast.py`; `analysis.pair_table` / `controls` / `calibrate_all` (loop versions kept: `pair_table_reference`, `controls_reference`, `core.calibrate`) | class FastEqualsReference (2 tests), `test_fast_calibration_equals_reference` | `OTO_run_status_2026-11-29.json` (key seconds) |
| I023 per-file test times | DONE, each file alone | - | - | table below |
| I024 inspection table | DONE (table only; no inspection, no anchors built) | `run_real.run` | none | `OTO_pairs_to_inspect.tsv` |

## B2. Speed and test times (measured)

Whole command `python oto.py real`: **109 s** (before: 575 s). Per-pair measures for 3 windows 2.9 s, controls 15.6 s, calibration 2.3 s, position classes 3.8 s. The rest is reading tables and GFF (19 s), J4 recomputation (18 s), joins with RBH and GENESPACE (41 s), Pfam and writing (8 s).

Test files, each run alone: CLI and fixture 120 s; calibration 24 s; otosynteny 6 s; position / fast 3 s; legacy regression 3 s; six-frame 2 s; profiles 0.1 s. 106 tests, all OK. Under heavy load the CLI file once took more than 170 s (exact time not captured); one subprocess self-test run was then replaced by an in-process check.

## B3. Position-aware measure

Anchors = shared neighbours, in Gar order. The partner must lie inside the interval bounded by the Mac partners of the nearest anchor on each side, in the direction of the block (forward or reversed). Insertions, deletions and local rearrangements pass as long as the partner stays inside that interval. Measured separately: rank displacement among partnered genes (pos_offset), immediate-neighbour agreement (0 to 2 sides), order, orientation. A partner outside the interval while a tandem-array gene sits directly beside a focal gene is unresolved, not discordant.

**Classes, all 17,614 pairs (+-5 is primary):**

| class | +-3 | +-5 | +-10 |
|---|---|---|---|
| neighbourhood-supported (unchanged) | 17,310 | 17,460 | 17,547 |
| position-supported | 17,182 (98%) | **17,314 (98%)** | 17,358 (99%) |
| neighbourhood-supported, position-discordant | 109 | 124 | 127 |
| neighbourhood-supported, position unresolved | 19 | 22 | 62 |
| neighbourhood-discordant | 42 | 42 | 41 |
| unresolved | 262 | 112 | 26 |

Without pairs flagged for excluded assembly intervals, +-5: 17,312 position-supported of 17,602.

**Controls at +-5 (17,614 each unless stated):**

| group | neighbourhood-supported | position-supported | of these, another partnered gene holds the predicted rank |
|---|---|---|---|
| observed | 17,460 | 17,314 | 24 |
| POS- long-block anchors (16,372) | 16,283 | 16,213 | 22 |
| NEG- adjacent gene (shift 1) | 17,414 | 2,209 | 2,198 |
| NEG- shift 2 | 17,408 | 802 | 800 |
| NEG- shift 3 | 17,366 | 420 | 411 |
| NEG- shift 5 | 16,562 | 24 | 22 |
| NEG- random, same chromosome | 331 | 10 | 10 |

The adjacent-gene control drops from 99% supported (neighbourhood) to 13% (position). What still passes is almost only one case: the replacement gene has no one-to-one partner of its own and lies inside the same interval. Position cannot reject that case; the column pos_other_at_predicted flags it (with the flag, 11 of 17,614 adjacent replacements pass). For real pairs the flag is set on 24 position-supported pairs.

**Threshold sensitivity, neighbourhood class, +-5:** 0.05 and 0.2: 17,460; 0.5: 17,427; 0.8: 16,550 (94% of all); 1.0: 12,476 (71%). The table holds +-3, +-10 and the controls too.

**Position support by identity quintile, +-5:** Q1 98.8%, Q2 99.0%, Q3 99.0%, Q4 98.7%, Q5 97.3%; pairs without a quintile 95%. Jaccard quintiles: 98.8 / 99.0 / 98.8 / 98.7 / 97.3%.

**Divergence on the position-supported core, +-5:** median identity 0.9624, median J4 0.7792, Spearman 0.9717 (full set 0.9621, 0.7778, 0.9718). The 124 position-discordant pairs are not more divergent (median identity 0.9627).

**Pfam enrichment on the position-supported core, identity quintiles, original membership:** Q5 17 / 18 / 21 of 23 families kept (+-3 / +-5 / +-10); Q1 38 / 41 / 42 of 42.

**Inspection table:** 203 pairs (18 neighbourhood-discordant in all windows, 61 in some windows, 124 position-discordant only), with ids, gene names, coordinates, strands, identity, J4, RBH, GENESPACE hit / anchor / block, classes per window, nearest partnered flanking genes with their Mac partners and positions, and both protein sequences.

## B4. Limits and open points

- A replacement by a neighbouring gene that has no partner of its own is not rejected by position. Only sequence or DNA evidence can separate those.
- No separate real POS- set with insertions or rearrangements was built. The planted fixture covers insertion, deletion, inversion and breakpoint cases; the real POS- set is the long-block anchors (99.6% position-supported among the neighbourhood-supported ones).
- The figure of Addendum 1 was redrawn from the rerun tables; it does not show the position classes yet.
- No position threshold beyond the interval rule. Rank displacement and immediate-neighbour agreement are there for a stricter rule if the author wants one (D9 stays open).
- Items I020, I021 and I024 have no unit test of their own.
