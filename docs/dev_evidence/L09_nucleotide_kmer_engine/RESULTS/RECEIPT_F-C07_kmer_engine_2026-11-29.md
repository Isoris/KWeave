# Acceptance receipt F-C07: shared nucleotide k-mer engine (lane L09), 2026-11-29

**Status: IMPLEMENTED_TESTED** (library + CLI + 52 passing tests on a synthetic fixture).
Everything below marked "fixture" is a synthetic test. **No production result exists**: no real read set was opened, no real
genome was scanned, no whole-genome k-mer table was built. No git commit (the lane folder is not a repository; all files are new,
so there is no diff). One row L09 appended to `F:\data\_WL_GFC_SD_closure_2026-11-29\LEDGER.tsv`; nothing else outside the lane was written.

Lane: `F:\data\_WL_GFC_SD_closure_2026-11-29\L09_nucleotide_kmer_engine\` (PROMPT.md, INPUTS.md, SOURCES\, code\, RESULTS\).

## 1. Existing K1-K6 code found; reuse vs change

| Existing (read only, not edited) | What it holds | In the engine |
|---|---|---|
| `F:\data\manuscript_ready\_worklines_2026-11-26\W35_population_markers_encodings\code\` (M129): `w35_common.py`, `w35_count.py`, `03_design_markers.py` + 16 more | K1-K5 filter cascade for gene-family clusters, K6 depth fallback, numpy canonical 31-mers, bitmap prefilter, read batches joined by N, estimators | **Reused by design**: same 2-bit code and canonical rule (test proves identical integers); prefilter idea; N-joined read batches; `nonoverlap` rule (>= 3 markers >= k bp apart); K2 / K3 formula = estimator `assembly_ratio`; K4 / K5 = `copy_presence` (cut 0.25). **Changed**: any k 1-32 (W35 fast path is k = 31 only), faster k-mer routine, chunk threads, on-disk cache, one target interface, levels, exclusion lists, GC-matched depth. |
| `F:\data\manuscript_ready\_figure_upgrades_2026-11-26\U1d_SD_group_kmer_WGS\code\kmer_lib.py` (+ 9 scripts) (M130) | genome scan with hit positions; core / copy / junction classes; 10 % trimmed mean; copy sum | **Reused**: scan with positions; hypothetical junction targets; `centre='trimmed_mean'`; estimator `copy_sum`. |
| `D:\5S_kmer_pilot_2026-11-28\` (WL01; L01 / L02 code, 22 scripts) | 5S detection and separability, k > 32 as a uint64 pair | **Not reused** (it is an analysis lane with its own paths). 5S classes are a definition file here. Its k > 32 representation is not in the engine. |

K1-K6 meanings are unchanged; they are written in `code\target_definitions\K_ROLE_CROSSWALK.tsv` (card text, engine expression,
what stays the caller's job). A K-role is a label column (`k_role`), never derived by the engine. Pilot results and scripts are untouched;
**the pilot numbers were not regenerated through the engine** (that would be a run on real data).
Not built as presets: the W35-specific filters (flank 20-250 kb, RefSeq <= 1, >= 50 % prevalence, cohort biSNP filter). The engine
gives the columns (prevalence, `count@<extra reference>`, exclusion BED) and the caller applies those cuts.

## 2. Source files written (`code\`)

| File | Non-blank lines | Role |
|---|---|---|
| `nkmer\core.py` | 383 | 2-bit encoding, exact canonical k-mers (k 1-32), candidate index, chunk / thread scans, tracts, FASTA / BED, hashing |
| `nkmer\cache.py` | 185 | on-disk count store, `reference_counts`, CacheReport, integrity errors |
| `nkmer\targets.py` | 140 | Target / TargetSet (one interface for repeat, gene, SD, junction, control, negative), table reader |
| `nkmer\spectra.py` | 94 | **Layer 1**: multi-k profiles, multiplicity and joint spectra |
| `nkmer\markers.py` | 473 | **Layer 2**: `discover()` = incidence, genomic screen, exclusion, levels, resolvability, separation |
| `nkmer\dosage.py` | 375 | **Layer 3**: `count_reads()`, GC-matched ControlDepth, estimator registry, `estimate_dosage()`, `identifiability()` |
| `nkmer\readers.py` | 78 | FASTA / FASTQ source; BAM / CRAM interface (pysam imported only when used) |
| `nkmer\settings.py` | 80 | the one settings block (each value marked existing or proposal) |
| `nkmer\fixture.py` | 222 | synthetic fixture + read simulator |
| `nkmer\__init__.py` | 18 | public API |
| `nkmer_cli.py` | 250 | CLI |
| `nkmer_paths.json` | 7 | paths file (reference, exclusion BED, cache directory): data, not code |
| `tests\test_nkmer.py` | 572 | 52 tests |
| `target_definitions\MIR430_classes.tsv`, `5S_classes.tsv` | 9 + 9 | miR-430 and 5S class definitions, separate files (from spec 05 section 3.1) |
| `target_definitions\TARGET_TABLE_TEMPLATE.tsv`, `K_ROLE_CROSSWALK.tsv` | 14 + 10 | target table format; K1-K6 crosswalk |

## 3. Executable examples

CLI (from `code\`):

```
python nkmer_cli.py                       # no argument = self-test on the fixture (exit 0 = PASS)
python -m unittest discover -s tests -v   # 52 tests, about 1 minute
python nkmer_cli.py discover --targets <table.tsv> [--targets-fasta x.fa] [--exclude-fasta SINE.fa] [--exclude-bed x.bed]
python nkmer_cli.py dosage   --targets <table.tsv> --reads FISH1=fish1.fastq.gz --reads FISH2=a.fq.gz,b.fq.gz
python nkmer_cli.py profile  --fasta copies.fa --ks 15,21,31
python nkmer_cli.py throughput --mb 16
python nkmer_cli.py settings
```

Self-resolved: `--reference` (argument, else `NKMER_REFERENCE`, else `nkmer_paths.json`), `--exclude-bed`, `--cache-dir`
(argument, else `NKMER_CACHE`, else paths file, else the D: default), `--k`, `--out` (dated folder under the cache). `--targets`
and `--reads` cannot be guessed and are asked for by name. `spectrum` refuses a FASTA above 50 MB.

API (ran as written on 2026-11-29):

```python
import nkmer
from nkmer import fixture
fx   = fixture.build_fixture(r"<tmp>\fixture")                       # synthetic reference + target table
tset = nkmer.TargetSet.from_tsv(fx.targets_tsv, reference=fx.reference, fasta=fx.targets_fasta)
cat  = nkmer.discover(tset, k=31, reference=fx.reference, cache_dir=r"<tmp>\cache",
                      exclude_fasta=fx.exclude_fasta, exclude_bed=fx.exclude_bed)       # Layer 2, no reads
A, marker_ids, target_ids = cat.incidence_matrix()                   # sparse copy-by-marker counts; ids = plain str
counts, report = nkmer.count_reads(cat.markers.kmer_int.to_numpy(), cat.k,
                                   lambda: fixture.simulate_reads(fx, "POS-spike"),    # any iterable of read sequences
                                   cache_dir=r"<tmp>\cache", source_id="fixture|POS-spike")
res  = nkmer.estimate_dosage(cat, counts, sample="POS-spike")        # Layer 3
prof = nkmer.multik_profile(seq_a, seq_b, ks=(15, 31))               # Layer 1
```

For F-C08: join on `target_id` (string) in `cat.incidence`, `cat.occurrences`, `cat.target_resolution`; HOG / clade ids go in as
`level:<name>` columns of the target table; `cat.panel(level, group)` returns the markers specific to one group.

## 4. Fixture and expected result (synthetic, seed 20261129)

Reference: 2 contigs, 112 kb random sequence with planted elements (`nkmer\fixture.py`, docstring lists all):
repeat family A (A1: 2 identical copies + 1 with 2 substitutions + 1 reverse-complemented; A2: differs in a 40-bp block),
GC-rich repeat family H (3 identical), gene family G (G1 with one N and one IUPAC R; G2; divergent G3; an unannotated fragment of G1
elsewhere = off-target), SD block pair, a SINE (exclusion FASTA), an exclusion BED interval, a stretch shared by two families,
40 single-copy controls (20 / 10 / 10 at 50 / 75 / 30 % GC), NEG-CTRL_dup (control planted twice), NEG-absent_sequence,
a hypothetical tandem junction. Reads: error-free, 150 bp, both strands, 40x per homologue.

Expected vs observed (output of `python nkmer_cli.py`, 2026-11-29; tolerances: group dosage +-15 %, copy value +-0.25, GC-biased sample +-20 %):

```
                                                     check  expected  observed   ok       status
               cache reuse: second discover counts nothing       0.0     0.000 True          NaN
                            POS-1x subfamily:A1 (direct_q)       4.0     4.373 True    ESTIMATED
                            POS-1x subfamily:A2 (direct_q)       3.0     3.206 True    ESTIMATED
                                POS-1x family:A (direct_q)       7.0     7.065 True    ESTIMATED
                                POS-1x family:H (direct_q)       3.0     3.203 True    ESTIMATED
                    POS-1x subfamily:G_s1 (assembly_ratio)       2.0     1.959 True    ESTIMATED
                        POS-1x family:SD1 (assembly_ratio)       2.0     2.143 True    ESTIMATED
                            POS-1x copy:G2 (copy_presence)       1.0     0.937 True     DETECTED
                            POS-1x copy:G3 (copy_presence)       1.0     1.046 True     DETECTED
                         POS-1x copy:A1_c3 (copy_presence)       1.0     1.031 True     DETECTED
   POS-1x copy:JUNC_A2_tandem_hypothetical (copy_presence)       0.0     0.000 True   UNRESOLVED
           POS-1x copy:NEG-absent_sequence (copy_presence)       0.0     0.000 True NOT_DETECTED
       POS-1x shared:FIX_GENE_G|FIX_SD1 (shared_abundance)       3.0     2.889 True    ESTIMATED
                         POS-spike subfamily:A1 (direct_q)       4.0     3.656 True    ESTIMATED
                         POS-spike subfamily:A2 (direct_q)       5.5     5.892 True    ESTIMATED
                             POS-spike family:A (direct_q)       9.5     9.323 True    ESTIMATED
                             POS-spike family:H (direct_q)       4.5     4.587 True    ESTIMATED
                 POS-spike subfamily:G_s1 (assembly_ratio)       1.5     1.585 True    ESTIMATED
                     POS-spike family:SD1 (assembly_ratio)       2.0     1.846 True    ESTIMATED
                         POS-spike copy:G2 (copy_presence)       0.5     0.516 True     DETECTED
                         POS-spike copy:G3 (copy_presence)       0.0     0.000 True NOT_DETECTED
                      POS-spike copy:A1_c3 (copy_presence)       1.0     0.800 True     DETECTED
POS-spike copy:JUNC_A2_tandem_hypothetical (copy_presence)       0.5     0.354 True     DETECTED
        POS-spike copy:NEG-absent_sequence (copy_presence)       0.0     0.000 True NOT_DETECTED
    POS-spike shared:FIX_GENE_G|FIX_SD1 (shared_abundance)       2.0     1.875 True    ESTIMATED
                            POS-gcbias family:H (direct_q)       3.0     3.250 True    ESTIMATED
SELF-TEST PASS  (synthetic fixture; not a production result)
```

Largest observed errors: group dosage 9.3 % (A1, one 70-word tract), copy value 0.20 (A1_c3, two short tracts), GC-biased
sample 8.3 % with GC matching against 69 % low with one global depth (0.92 for 3). Structural expectations checked by the tests:
A1_c1 = A1_c2 = A1_c4 reported "indistinguishable", UNRESOLVED at copy level, resolved at subfamily; A1_c3 has 62 copy-specific words
= 2 tracts = 2 independent markers (FRAGILE, below 3); 41 windows over the N / R give no k-mer; the 120 words of the off-target
fragment are rejected; 150 SINE words and 200 BED words removed and counted per class; 90 shared words kept as SHARED.

## 5. Test output (`python -m unittest discover -s tests -v -b`, 2026-11-29; module prefix removed)

```
test_another_reference_is_never_answered_from_the_cache ... ok
test_changed_batch_file_raises_instead_of_recounting ... ok
test_new_targets_count_only_the_missing_kmers ... ok
test_reads_second_call_does_not_open_the_stream ... ok
test_same_source_id_with_other_reads_is_refused ... ok
test_second_call_does_no_counting ... ok
test_validated_flag ... ok
test_discover_and_dosage_commands_write_the_tables ... ok
test_no_argument_runs_the_self_test ... ok
test_settings_block_is_the_only_source_of_defaults ... ok
test_NEG_ambiguous_bases_never_give_a_kmer ... ok
test_canonical_equals_string_implementation_for_every_k ... ok
test_chunks_and_threads_do_not_change_a_scan ... ok
test_integer_helpers ... ok
test_k_outside_1_32_is_refused ... ok
test_regression_same_integers_as_the_pilot_code
W35 (M129) and U1d (M130) k-mer integers are reproduced exactly (pilot files are read, never changed). ... ok
test_reverse_complement_gives_the_same_kmers ... ok
test_tracts ... ok
test_joint_spectrum_keeps_missing_apart_from_zero ... ok
test_profile_depends_on_k_for_diverged_copies
G3 has a substitution every 20 bp: no shared 31-mer with G, but shared 11- and 15-mers. ... ok
test_profile_identical_fragment_and_strand ... ok
test_set_and_multiset_jaccard_are_different_quantities ... ok
test_spectrum_matches_a_counter_and_does_not_depend_on_buckets ... ok
test_NEG_ambiguous_positions_in_a_target
G1 holds N at 300 and R at 310: 41 windows give no k-mer. ... ok
test_NEG_exclusion_fasta_and_bed ... ok
test_NEG_off_target_copy_rejects_the_markers ... ok
test_controls_single_copy_only ... ok
test_determinism_of_the_catalogue ... ok
test_duplicated_targets_are_reported_as_not_separable ... ok
test_identifiability ... ok
test_incidence_equals_a_string_oracle ... ok
test_near_match_audit_sees_sibling_copies ... ok
test_negative_and_hypothetical_targets ... ok
test_reference_counts_equal_a_string_oracle ... ok
test_repeat_gene_and_sd_targets_share_the_interface ... ok
test_reverse_complement_copy_has_the_same_markers ... ok
test_shared_between_families_is_kept_as_SHARED_not_allocated ... ok
test_shared_targets_levels
A1 / A2 share 140 k-mers: specific to family A, not to a subfamily. Counts follow from the construction. ... ok
test_target_table_round_trip_and_class_definitions ... ok
test_without_a_reference_nothing_is_called_specific ... ok
test_NEG_shuffled_kmers_are_not_found ... ok
test_POS_gc_matched_normalisation_recovers_a_gc_rich_unit ... ok
test_POS_spike_ins_recovered_within_the_stated_tolerance ... ok
test_determinism_of_counts_and_estimates ... ok
test_different_estimators_per_target_type_same_interface ... ok
test_estimator_registry_and_trimmed_mean ... ok
test_fastq_reader_and_bam_interface ... ok
test_holdout_controls_check_the_normaliser ... ok
test_missing_is_not_zero ... ok
test_read_counts_equal_a_string_oracle ... ok
test_shared_abundance_is_reported_not_allocated ... ok
test_statuses_never_say_absent ... ok
----------------------------------------------------------------------
Ran 52 tests in 60.367s

OK
```

Rerun after the last edit (list-of-str ids in `incidence_matrix`): `Ran 52 tests in 55.364s, OK`.
Positive controls: POS- samples, string-oracle equalities. Negative: NEG- tests (ambiguous bases, off-target, exclusion,
shuffled k-mers, duplicated control, absent sequence, global depth under GC bias). Regression: integers equal to W35 and U1d code.

## 6. Schemas

**Cache** (`<cache_dir>\<kind>\<source sha256[:24]>_k<k>\`, kind = `reference` or `reads`):
- `manifest.json`: schema `nkmer-countstore-1`, kind, source_hash (sha256 of the reference file; for reads, of the source id string),
  source_label, k, engine_version, min_count_preserved, contigs, source_stats (n_sequences / n_bases, or n_reads / n_bases),
  batches[] = file, sha256, target_set_hash, n_kmers, n_nonzero, has_positions, created, validated, validated_by, validated_note.
- `batch_NNNN.npz`: `kmers` (uint64, sorted), `counts` (int64), and for a reference `hit_idx`, `hit_contig`, `hit_pos`.
- Key = source hash + k + target-set hash per batch. A request is answered from all batches; only k-mers held by none are counted
  and written as a new batch. Every request returns a CacheReport (requested / from cache / counted now / batches / store).
  A changed batch file, or other reads under the same source id, raises `CacheIntegrityError`: nothing is recounted silently.
- `<cache_dir>\file_fingerprints.json`: sha256 of a reference per (path, size, mtime).

**Layer 2 outputs** (`Catalogue.write`):
- `marker_candidates.tsv` (all candidates, accepted and rejected): kmer, k, gc_count, max_homopolymer, distinct_dimers, softmask_frac,
  target_class, k_role, n_targets, target_occurrences, anchor_target, anchor_pos0, ref_count, ref_in_target, off_target,
  count@<extra reference>, excluded_by, quality_flags, and per level L: group@L, specific@L, prevalence@L, core@L, q@L, region@L,
  nonoverlap@L; finest_level, status (ACCEPT / SHARED / REJECT / CONTROL_OK / CONTROL_REJECTED / UNSCREENED), reason,
  near_other_class, near_same_class, near_exclusion.
- `marker_copy_incidence.tsv`: kmer, target_id, count, first_pos0. `marker_occurrences.tsv`: kmer, target_id, pos0.
- `resolvability.tsv` (per level and group): n_members, target_types, target_classes, n_candidate_kmers, n_specific, n_core,
  n_regions_specific, n_regions_core, n_nonoverlap_specific, n_members_with_specific, dosage_basis, nearest_competitor,
  n_shared_with_nearest, status (RESOLVED / FRAGILE / UNRESOLVED / UNSCREENED).
- `separation.tsv`: level, group_a, group_b, n_shared, n_only_a, n_only_b, jaccard, note.
- `target_resolution.tsv` (per target): length, n_valid_windows, n_distinct_kmers, per level group / n_specific_carried / status,
  finest_level_resolved, finest_level_with_any_marker, indistinguishable_from.
- `exclusion_impact.tsv` (per class): n_candidate_kmers, removed_by:<source>, n_removed_any, n_kept.
- `marker_panel.tsv` / `.fa`, `targets.tsv`, `targets_sequences.fa`, `run_manifest.json` (hashes, settings, cache reports).

**Layer 3 outputs** (`DosageResult.write`):
- `sample_copy_estimates.tsv`: sample, level, group, target_types, target_classes, estimator, estimate, scale, n_members_reference,
  n_markers_eligible / missing / censored / used, n_regions, n_independent_markers, region_q1, region_q3, region_min, region_max,
  control_depth_global, n_controls, status, qc_flags, note. Statuses: ESTIMATED, ESTIMATED_SUBSET_OF_COPIES, DETECTED, NOT_DETECTED,
  UNRESOLVED, NOT_COUNTED, NO_ELIGIBLE_MARKER, NO_CORE_MARKER, NO_MULTICOPY_MARKER. The words "absent" and "lost" are never written.
- `marker_counts.tsv`: sample, kmer, status, target_class, finest_level, gc_count, count, censored, depth_denominator,
  n_controls_in_bin, gc_fallback, normalised.
- `control_depth.tsv`: sample, gc_count, n_controls, median, q1, q3, depth_used, n_controls_used, fallback.

**Layer 1** returns tables: profile (a, b, k, lengths, windows, n_distinct, n_shared, jaccard_set, jaccard_multiset, containment_a_in_b,
containment_b_in_a); spectrum (label, multiplicity, n_distinct_kmers, n_occurrences; multiplicity -1 = not counted).

## 7. Measured throughput (synthetic random sequence, k = 31, `python nkmer_cli.py throughput`; machine shared with other workers)

| Case | 1 thread | 8 threads |
|---|---|---|
| k-mer generation only, 16 Mb | 14.7 Mb/s | - |
| reference scan, 16 Mb, 200,000 candidates (half present) | 6.0 Mb/s | 24.6 Mb/s |
| read counting (150-bp reads), 16 Mb, 200,000 candidates | 5.1 Mb/s | 17.9 Mb/s |
| reference scan, 8 Mb, 2,000,000 candidates (1 in 8 windows is a hit) | 1.3 Mb/s | 5.8 Mb/s |
| read counting, 8 Mb, 2,000,000 candidates | 1.4 Mb/s | 7.0 Mb/s |

For comparison, the W35 routine `kmers_canonical_fast` measured 3.6 Mb/s on the same machine in the same hour (k-mer generation only).
Arithmetic from the first rows, **not a run**: one pass over a 988-Mb haplotype is about 1 minute; one 10-Gb read set (about 10x of one
fish) is about 9 to 25 minutes depending on panel size. Results do not depend on chunk size or thread count (tested).

## 8. Known limitations

1. k <= 32 only (one uint64). k = 35 of spec 05 is not available; the 5S lane code has a two-integer form that was not ported.
2. Reads in the tests are error-free. The pilots used 0.2-0.5 % errors; no error model, base-quality filter or duplicate handling here.
3. GC matching uses the GC count of the k-mer, not of the fragment. On the fixture it works because GC is regional.
4. Tracts are anchored on one copy (the first carrier by id); positions in other copies are not aligned. A long unique stretch is one
   tract; the count of independent markers (>= k bp apart, M129 rule) is reported next to it and drives RESOLVED / NOT_DETECTED.
5. Off-target for targets given as sequences (no coordinates) = reference count minus occurrences in the targets; exact only when
   the targets do not overlap each other. Interval targets use coordinates.
6. `assembly_ratio` without core markers (divergent copies) uses the markers shared by >= 2 copies and is flagged
   ESTIMATED_SUBSET_OF_COPIES: not a whole-group dosage (fixture family G: 2.38 for a true 1.5). `copy_sum` is the alternative.
7. Not implemented: mixture deconvolution y = A x (only rank / conditioning in `identifiability`), leave-copy-out and simulated
   variant-dropout recovery, panel-size sweeps (spec 31 section 4), phylogenetic provenance columns (F-C08), the 2-fish comparison table.
8. `BamSource` is untested: pysam is not installed. No external counter backend: jellyfish, KMC and samtools are not on PATH.
9. `reference_spectrum` needs one pass per hash bucket: fine for small sequences, not meant for a 1-Gb genome.
10. The read cache trusts the caller's source id (file name + size + time for FASTQ); content is not hashed. Batches are never
    evicted; a store is loaded whole in memory. The "validated" flag is set by hand and not required by default.
11. Near-match audit (one substitution) is against the catalogue and exclusion lists; against the whole reference only on request.
12. Ploidy scale is declared by the caller (`ploidy_factor`, `scale`); the engine cannot check it.

## 9. Dependencies

Python 3.11.9, numpy 2.3.4 (needs numpy >= 2.0 for `bitwise_count`), scipy 1.17.1 (sparse), pandas 2.3.3. Standard library otherwise.
Optional and absent: pysam. Tests: unittest (pytest is not installed). No WSL, nothing installed.

## 10. Open decisions for the author

1. **Reference of a panel**: Gar file, Mac file, or the combined GarMac file of v1.0.1? `nkmer_paths.json` currently points to
   `fClaHyb_v1.0.1_Gar_LG.fa` (my choice of placeholder, following W35 where the other haplotype is a second count, not a filter).
2. **Proposals in the settings block** (not approved): homopolymer run >= 12 and <= 5 distinct 2-mers as rejection flags; extreme GC
   margin 3 (flag only); >= 10 controls per GC bin, neighbour bins up to +-3, then global median; every 5th control held out;
   control depth < 5 = LOW_DEPTH; default estimator per target type (repeat_unit direct_q, gene and sd_block assembly_ratio);
   chunk 1 Mb; threads min(8, CPUs); cache under `D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\cache`.
3. **Resolvability rule**: kept the M129 rule (>= 3 non-overlapping markers) as the status rule and report tracts beside it. Or
   should tracts (spec 31) decide?
4. **Zero-count controls**: included by default (closure note 39 lists it as a sensitivity). Keep, or exclude by default?
5. **Reading BAM / CRAM on Windows**: pysam and samtools are absent. Options: install pysam for Windows if a wheel exists, convert
   with samtools under WSL (needs your go), or count on Galaxy. The engine only needs an iterable of read sequences.
6. **k = 35**: needed? It means a second code path (two integers per k-mer).
7. **Registry**: no method ID was created. Should the engine get a method card, with M129 / M130 pointing to it?
8. **Cache validation**: who marks a batch "validated", and should production require it (`require_validated=True`)?
9. Noted in passing: WORKLANES.tsv says the 5S lane is `D:\_WL_5S_2026-11-28`; on disk the folder is still `D:\5S_kmer_pilot_2026-11-28`.

Next consumers: F-C08 (HOG / clade panels on L08 copy ids), 5S lane L03 / L04 and miR-430 (target tables to be written by those lanes).

---

# Addendum 1 (2026-11-29, after the author's addendum `D:\_APPENDUM_raw_spec_recovery_2026-11-29\`)

**Status: IMPLEMENTED_TESTED for points 1-5 and 8; point 6 reference side RUN for miR-430 and controls, 5S: see A6; read side PREPARED, NOT RUN; point 7 verified.**
What was built before is kept; only missing parts were patched. Sections 1-10 above describe the state before this addendum; where
they differ (columns, statuses, decisions 1 and 3, limitations 2, 6, 7, 8), this addendum is the current text.
Engine version `nkmer 0.2.0`. No commit (not a repository). No WSL, nothing installed, no cohort run, no real read counted.
Specs read for this addendum: listed with md5 in `INPUTS.md` section 6.

**One incident to know about.** When I updated my own row of `F:\data\_WL_GFC_SD_closure_2026-11-29\LEDGER.tsv`, the first command assumed
CRLF line ends; the file is now LF-only, so the command treated the file as one line and overwrote the header cells `needs`, `state`
and `next_step` plus the id `L01`. I saw it in the command output, restored the exact text within about a minute, and checked: 14 rows,
10 columns each, header and L01 back. Then I updated row L09 with a guarded command. If another session read the ledger in that minute,
it saw a wrong header.

## A0. Requirements-to-code map

| Point | Requirement | Code | Tests (file `tests\test_addendum1.py` unless noted) |
|---|---|---|---|
| 1 | combined Gar + Mac screen, incidence per haplotype | `markers.discover(haplotypes=, background=)`; columns `ref_count@<hap>`, `ref_in_target@<hap>`, `off_target@<hap>`, `off_target_outside_background`, `haplotype_label`; `incidence.haplotype` | TestCombinedReferenceHaplotypes (7) |
| 1 | shared word retained and labelled | `haplotype_label = shared_between_haplotypes` (never a rejection reason) | test_POS_shared_words_are_retained_and_labelled_shared |
| 1 | Gar marker evaluated in the Gar background | `background="own"` (default), `"all"`, or a tuple such as `("Gar",)`; status `OUT_OF_BACKGROUND` | test_own_background..., test_population_background_one_haplotype, test_NEG_all_background... |
| 1 | conspecific / alternate genomes | `extra_references={name: path}` -> `count@<name>` (reported, never a filter) | existing |
| 1 | panel bound to the approved reference by hash | `approved_reference_sha256=`; `Catalogue.panel_version` (hash of reference sha256 + targets + k + exclusions + haplotypes + background + settings), written in `run_manifest.json` and `marker_panel.tsv`; `nkmer_paths.json` now names the GarMac v1.0.1 file and its sha256 | test_panel_is_bound_to_the_reference_hash |
| 2 | all informative markers, grouped by tract and region | `core.tracts(keys, pos, k, block)`; `Settings.region_block_bp`; columns `region@L`, `n_tracts_specific`, `n_regions_specific`, `n_regions_core`, `max_region_share` | test_resolvability_is_decided_on_regions..., `test_nkmer.py` test_tracts |
| 2 | resolvability on regions; old rule beside it | status from `n_regions_specific`; `n_nonoverlap_specific` + `historical_min3` reported only | same |
| 2 | leave-copy-out | `validation.leave_copy_out(cat, level)` | test_leave_copy_out |
| 2 | panel-size sweep with a discriminator | `validation.panel_size_sweep(...)`: recovered / falsely called / no call per size | test_panel_size_sweep_has_a_discriminator |
| 2 | error and variant dropout | `fixture.simulate_reads(error_rate=, with_quality=)`, `fixture.add_variant_sample`; flag `DISCORDANT_REGIONS` | test_POS_reads_with_sequencing_errors, test_planted_variants_in_marker_positions |
| 3 | mixture only where identifiable | `dosage.mixture_design`, `dosage.mixture_estimate`; table `DosageResult.mixture` / `mixture_components.tsv` | TestMixtureGate (3) |
| 3 | 2.38 vs 1.5 | `dosage.est_assembly_ratio` (subset scaled by copies covered, relabelled) | test_regression_family_G_subset_is_not_the_whole_family |
| 4 | BAM stream without installs | `nkmer\bamio.py` (BGZF + BAM reader, test writer); `readers.BamSource`, `ReadPolicy`, `mask_low_quality`, `CramSource` | TestBamReaderAndReadPolicy (7) |
| 4 | FASTQ quality filter | `readers.iter_fastx(with_quality=True)`, `FastxSource(policy=)` | test_fastq_quality_filter_matches_the_bam_reader |
| 5 | cache identity = source + read policy + k; panel version per batch | `dosage.count_reads(policy=, panel_version=, compatible_panel_versions=)`; `cache.CountStore` batch tag | TestCacheIdentity (3) |
| 5 | k = 25 and 31 | any k 1-32 | test_k25_and_k31_give_the_same_dosage |
| 6 | bounded pilot | `code\pilot\pilot_5S_miR430.py`, `pilot_inputs.json` | real data, section A6 |
| 8 | groups are input | target table `level:<name>` columns; no grouping code exists in the engine | - |

New target type `context` (an interval that is target territory but not a counted copy, e.g. the array around annotated units, or the
other haplotype's copies) and target field `haplotype` (for targets without coordinates).

## A1. Combined reference (answers open decision 1)

- The reference is the combined file; each contig belongs to a haplotype by its name prefix (`Gar = C_gar_`, `Mac = C_mac_`).
- A word outside every target makes a marker off-target only in its background. Default background = the haplotype of the marker's own
  copies. `("Gar",)` = a population panel for Gar fish: Mac copies stay in the incidence but form no group. `"all"` = both haplotypes
  count (reads of an F1).
- Labels: `own_haplotype_only`, `shared_between_haplotypes`, `cross_haplotype_offtarget` (outside every target in a haplotype that is not
  its background: kept, counted in `off_target_outside_background`), `not_in_reference`.
- Fixture (`fixture.build_haplotype_fixture`): two contigs hapA / hapB; family X with two identical copies on A and one on B; words shared
  by both, A-only, B-only; an A fragment planted on B (cross-haplotype) and one planted on A (own-haplotype off-target); a control whose
  sequence also exists on the other haplotype. Expected and observed: shared words ACCEPT at family level and labelled shared; A-only
  words specific to subfamily X_A; the cross-haplotype words stay markers of X_A under "own" and are REJECT under "all"; the own-haplotype
  off-target words are REJECT in both; under `("hapA",)` the B-only words are OUT_OF_BACKGROUND and the shared words become core markers
  of the A copies. Per-haplotype counts equal a string oracle.

## A2. Markers: regions, validation tools (answers open decision 3)

- Tract = chain of overlapping words (words that tag one variant are one tract). A tract longer than `region_block_bp` (PROPOSAL 150
  start positions, about one read) is cut into regions. Resolvability: RESOLVED = at least `min_regions_resolved` regions (PROPOSAL 3),
  FRAGILE = some marker but fewer, UNRESOLVED = none. `historical_min3` (>= 3 words >= k bp apart, M129) is a column and decides nothing.
- Fixture examples where the two rules differ: subfamily H = 210 words in 1 tract = 2 regions (FRAGILE) although 7 non-overlapping
  words (old rule: resolvable); subfamily A2 = 2 regions, 4 non-overlapping words (FRAGILE vs resolvable). Copy G3 = 2 tracts, 8 regions
  (RESOLVED under both).
- Dosage uses the same regions: centre inside a region, then across regions. NOT_DETECTED needs >= 3 regions.
- Leave-copy-out (fixture, incidence only): subfamily level 14 of 14 held-out copies assigned to their own group; identical copies recall
  1.00; G1 / G2 recall 0.66 / 0.60; SD1_a carries 2.8 % of the markers of another group (the planted shared stretch): reported as
  false-assignment rate. Family level: G3 (divergent) recall 0.00 and pulled to SD1 = not recovered, shown as `correct = False`
  (the W35 finding "K3 rarely usable in divergent groups", now measurable per copy).
- Panel-size sweep (sample POS-spike, 3 random draws per size; regions kept per group):

| level | regions kept | evaluated | recovered | falsely called | no call |
|---|---|---|---|---|---|
| copy | 1 | 15 | 9 | 0 | 6 |
| copy | 2 | 15 | 9 | 0 | 6 |
| copy | 3 | 15 | 15 | 0 | 0 |
| copy | all | 5 | 5 | 0 | 0 |
| subfamily | 1 | 9 | 3 | 0 | 6 |
| subfamily | 2 or 3 | 9 | 6 | 1 | 2 |
| subfamily | 5 | 9 | 9 | 0 | 0 |
| family | 1 | 9 | 3 | 1 | 5 |
| family | 2 | 9 | 7 | 0 | 2 |
| family | 5 | 9 | 7 | 2 | 0 |
| family | all | 3 | 3 | 0 | 0 |

  The same table with 0.5 % read errors gives the same counts. "Falsely called" for a dosage row = a number was given and it is more than
  15 % off. These are fixture numbers: they show that the sweep discriminates, not which size is right for real panels.
- Read errors 0.5 % (pilots: 0.2-0.5 %): control depth falls to 0.856 of error-free = (1 - 0.005)^31, markers alike; all 12 expected values
  recovered within the stated tolerances (largest: A1 3.58 for 4; junction 0.33 for 0.5).
- Planted variants (sample POS-variant): substitution in one of the 3 core tracts of family A -> 7.44 for 7, region values 0 to 7.55,
  flag DISCORDANT_REGIONS; 1-bp deletion in one tract of G2 -> 1.08, DETECTED, flag DISCORDANT_REGIONS; SD1_b replaced by a divergent
  allele -> 0.00, NOT_DETECTED with the note "a deletion or a divergent allele cannot be told apart", SD1_a 2.12 for 2.
- Off-target including SINE, GC-matched normalisation, copy-by-marker incidence, identifiability: unchanged from the first receipt, still tested.

## A3. Mixture gate and the 2.38 against 1.5

- **Cause.** Family G has three copies; G3 shares no 31-mer with G1 / G2. `assembly_ratio` had no core marker, used the words shared by
  G1 and G2, and multiplied their ratio (1.5 / 2) by all 3 copies. It extrapolated a subset to a copy it never measured. The estimator
  measured a sequence subset, not the family.
- **Fix.** Without core markers the value is scaled by the copies that carry the markers used (`n_copies_covered`), status
  `ESTIMATED_SUBSET_OF_COPIES`, note "SEQUENCE SUBSET: ... not of the whole group". POS-spike: 1.58 for the 1.5 of G1 + G2 (2 of 3 copies).
  POS-1x: 1.96 for 2 (the family is 3: the subset is not the family, and the row says so).
- **Whole family where identifiable.** `mixture_estimate`: copies the panel cannot tell apart are merged into one component; y = A x is
  solved by non-negative least squares only with full column rank and condition number <= `mixture_max_condition` (PROPOSAL 30) and
  every needed pattern counted. Otherwise status NOT_IDENTIFIABLE and no number.

| sample | group | components (estimate) | sum | planted |
|---|---|---|---|---|
| POS-spike | G | G1 1.10, G2 0.56, G3 0.00 | 1.66 | 1.5 |
| POS-1x | G | G1 1.04, G2 0.95, G3 1.07 | 3.06 | 3 |
| POS-spike | A | A1_c1+A1_c2+A1_c4 2.75, A1_c3 0.81, A2_c1+A2_c2 4.83, A2_c3 0.96 | 9.35 | 9.5 |
| POS-1x | H | H_c1+H_c2+H_c3 3.20 (one component, never split) | 3.20 | 3 |

  NEG- tests: G3 words not counted -> NOT_IDENTIFIABLE, no number, "missing, not zero"; condition limit 1.0 -> NOT_IDENTIFIABLE.

## A4. Reads

- **Installed readers (looked, nothing installed):** samtools, htsfile, bcftools, bgzip, sambamba, bamtools, picard, java, conda, mamba,
  micromamba: none on PATH; no conda / msys / cygwin folder; pysam, pybam, bamnostic, HTSeq, simplesam absent in Python 3.11 and 3.12.
- **Built:** `nkmer\bamio.py`, standard library only. Checks every BGZF block (magic, BC field, CRC32, size) and the EOF block.
  Gives flag, sequence, base qualities per record, for unaligned or aligned BAM.
- **Policy (`ReadPolicy`, part of the cache identity):** `min_base_quality` (a base below it becomes N and breaks every window over it;
  default 0 = the pilots' behaviour), `drop_flags` (default 0x900 secondary + supplementary), `keep_duplicates` (default True, the W25
  rule for tandem arrays), `pair_policy` ("both" = each mate is an independent read, so overlapping mates count the overlap twice, for
  markers and controls alike; "first_only"). Unmapped reads and every MAPQ are kept.
- **Tests on a BAM written in the test** (700-byte blocks, records across block borders, mapped / unmapped / paired / secondary /
  supplementary / duplicate flags, reads with and without qualities): records round-trip; counts equal a string oracle under 6
  policies; one Q5 base removes exactly 31 windows; FASTQ with the same reads gives the same counts; refused with `BamFormatError`:
  file cut inside a block, EOF block missing, EOF block damaged, wrong CRC, not BGZF, empty file. Fixture reads through a BAM = same counts.
- **One real file, format check only, no k-mer counted:** first 20,000 records of
  `D:\worklines_2026-11-27\U1d_SD_group_kmer\region_bam\CGA058_SRR40556527.region.bam` (samtools 1.22 / minimap2 output): 28 references,
  read length 134 (the W25 value), flags 18,956 mapped / 199 unmapped / 845 duplicates, mean base quality 36.3, EOF block present.
- **Speed (synthetic BAM, machine busy):** parsing 72,000 reads/s (10.7 Mb/s); BAM to counts about 4 Mb/s. A 10x fish (about 10 Gb)
  is about 45 minutes this way.
- **CRAM:** not decoded (reference-based, rANS codecs). `CramSource` raises with the approved routes: Galaxy (samtools fastq / view -b),
  or samtools under WSL with the author's go; the CRAM's own reference is needed. The 30 cohort files are CRAM.

## A5. Cache identity and k

- Read store key = sha256(source id + policy text) + k. Another quality threshold, flag, duplicate or pair policy = another store.
- Every batch carries the panel version; a request reuses only batches of the same version, or of versions the caller lists as
  compatible (the report names them). Same k-mer in two compatible batches with different counts raises.
- Missing stays NaN / NOT_COUNTED; a counted zero is zero; nothing is written as absent.
- k = 25 and 31 run through the same code (fixture: same dosages at k = 25; a copy tagged by 2 substitutions has 50 words instead of 62).
- **k = 35, cost only:** a k-mer no longer fits one 64-bit integer. Needed: two-integer k-mers in `core` (generation, index, lookup),
  the cache format, the GC / complexity helpers and all tests; sorting and matching pairs is about 2-4 times slower and twice the
  memory. Estimate: 1 to 2 days of code and tests. Not started.

## A6. Bounded real pilot, 5S and miR-430, reference side only (NOT cohort production)

Command (from `code\`): `python pilot\pilot_5S_miR430.py targets`, then `python pilot\pilot_5S_miR430.py reference`.
Inputs: `pilot\pilot_inputs.json` (md5 of each in `INPUTS.md` section 6). Reference: `D:\fClaHyb_v1.0.1_2026-11-29\fClaHyb_v1.0.1_GarMac_LG.fa`,
sha256 computed = `3f541018de23b4140b63dd7446f765dbaba56c98ab1834a74f19ca943d84f76a` = SHA256SUMS.txt. k = 31, background "own".
Outputs: `D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\pilot_5S_miR430_2026-11-29\` (targets\, reference_side\, logs).
Cache: `D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\cache\`.

**Timing.** One pass over the 1,894-Mb combined reference for all sets together: 1,247,070 distinct 31-mers, 5 min 27 s
(15:41:00-15:46:27, 8 threads, other jobs running, under 1 GB of free memory). My earlier arithmetic said about 1-3 minutes: it was
optimistic by a factor of 2 to 5 on this loaded machine. Each later set is answered from the cache (0 counted).

**Target sets** (built from existing lane tables; nested features are separate sets, the array is a context interval):
MIR430_S0_array (2 arrays), S1 hairpins (1,198 precursors), S2 hairpin-spacer junctions (2,396), S3 units (500, W25 unit table),
5S_S5_Gar / _Mac (31,143 / 18,882 copies of lane L01, gene +- 100 bp), CONTROLS_S9 (1,000 windows of 200 bp per haplotype).

**miR-430 against the W25 30-fish k-mer panel** (`D:\worklines_2026-11-26\W25_miR430_seed_test\kmer\final_panel.tsv`, built on the v1.0 Gar
file with jellyfish):

| W25 class | W25 array words | W25 panel | engine: off-target 0 in Gar | both | W25 only | engine only | panel words also in Mac |
|---|---|---|---|---|---|---|---|
| hairpin | 773 | 674 | 674 | 674 | 0 | 0 | 16 |
| junction | 718 | 654 | 654 | 654 | 0 | 0 | 0 |
| spacer | 71,326 | 30,608 | 30,608 | 30,608 | 0 | 0 | 220 |
| all | 72,817 | 31,936 | 31,936 | 31,936 | 0 | 0 | 236 |

- The prior panel is reproduced word for word on v1.0.1 (the LG15 mask changes nothing here). Array multiplicity agrees for 72,570 of
  72,817 words; the 247 others were not examined.
- New with the combined reference: 236 panel words also occur in the Mac haplotype. For Gar fish this does not matter; for F1 reads it does.
- Per set (assembly side only; not dosage):

| set, family | copies | candidate words | specific | regions | copies with >= 1 specific word | status |
|---|---|---|---|---|---|---|
| S1 hairpins, Gar | 922 | 877 | 759 | 45 | 376 | RESOLVED |
| S1 hairpins, Mac | 274 | 329 | 293 | 17 | 274 | RESOLVED |
| S2 junctions, Gar | 1,844 | 798 | 727 | 76 | 1,173 | RESOLVED |
| S2 junctions, Mac | 548 | 297 | 282 | 22 | 548 | RESOLVED |
| S3 units, Gar | 348 | 31,064 | 25,388 | 733 | 348 | RESOLVED |
| S3 units, Mac | 152 | 15,133 | 11,568 | 292 | 152 | RESOLVED |

- No hairpin, junction or unit word is in every copy with one multiplicity (`n_core = 0`): a "copies per unit" dosage needs the per-word
  multiplicity (`assembly_ratio`) or sub-groups, as the W25 pilot did with `array_count`.
- 546 of 922 Gar hairpins carry no family-specific word under "own": 36 hairpin words are shared with the Mac hairpins (21 kept as
  SHARED, 15 rejected for another reason) and 51 Gar-only words are rejected (off-target in Gar, or low complexity). Under a Gar
  background (`--background Gar`) the shared words become Gar markers. This is the case the addendum describes; I did not rerun with that background.
- Two annotated Gar precursors fall outside the W25 array interval: its start (1,442,993) lies 8 bp inside the first annotated
  precursor (1,442,985-1,443,054). A boundary convention to settle (closure note 39 already asks for it).

**5S against lane L01** (`REPORT_5S_context_separability_2026-11-28.txt`, section 0, k = 31, scheme P; copy = gene +- 100 bp).
A first attempt was stopped after 19 minutes: the pairwise-separation step was a Python loop, too slow for 31,143 copy-level groups.
It was rewritten (vectorised; rows not written above 200,000 pairs) and the set rerun from the cache, without a new scan.

Gar (set 5S_S5_Gar, discover 17 minutes from the cache, under 1 GB of free memory):

| category | copies (engine / L01) | exclusive 31-mers engine | exclusive 31-mers L01 | L01: of these with off-target hits | engine: specific (off-target 0 in Gar, quality kept) | % copies with >= 1 specific word (engine) | L01 % copies >= 1 exclusive | regions |
|---|---|---|---|---|---|---|---|---|
| dispersed | 52 / 52 | 11,952 | 11,952 | 362 | 11,518 | 100.0 | 100 | 108 |
| clustered | 5,047 / 5,047 | 75,004 | 75,004 | 2,143 | 61,626 | 94.4 | 99.9 | 2,183 |
| satDNA | 25,945 / 25,945 | 256,053 | 256,053 | 5,844 | 193,478 | 97.8 | 99.7 | 9,908 |
| ambiguous | 99 / - | 10,353 | - | - | 9,146 | 85.9 | - | 114 |

- The number of words exclusive to each category is identical to lane L01 in all three categories. This is the regression check on
  real data: same copies, same k, same exclusivity rule, independent code.
- The engine keeps fewer of them as specific (61,626 of 75,004 clustered; 193,478 of 256,053 satDNA) than L01 kept free of off-target
  hits. The definitions differ: L01 did not count hits inside 5S-carrying SatChain runs as off-target; this pilot has no run
  intervals as context, so words of satellite monomers without an annotated 5S copy count as off-target, and low-complexity words are
  rejected. Giving the runs as `context` rows would align the two. Not done here.
- The engine's universe is 369,166 distinct 31-mers for Gar; the L01 log says 480,821. Not explained (the exclusive counts agree).
- These are assembly-side counts of marker words, not copy numbers. Assembly stays primary for 5S.

Mac (set 5S_S5_Mac, discover 14.6 minutes from the cache):

| category | copies (engine / L01) | exclusive 31-mers engine | exclusive 31-mers L01 | L01: of these with off-target hits | engine: specific (off-target 0 in Mac, quality kept) | % copies with >= 1 specific word (engine) | L01 % copies >= 1 exclusive | regions |
|---|---|---|---|---|---|---|---|---|
| dispersed | 60 / 60 | 14,081 | 14,081 | 352 | 13,606 | 100.0 | 100 | 124 |
| clustered | 18,786 / 18,786 | 416,031 | 416,031 | 4,195 | 363,633 | 100.0 | 100 | 12,187 |
| ambiguous | 36 / - | 3,391 | - | - | 3,219 | 86.1 | - | 42 |

- Again identical exclusive counts in both categories.
- Haplotype labels of the 5S words: Gar 349,919 own haplotype only, 10,424 shared between haplotypes, 8,823 also outside every target
  in Mac; Mac 423,357 / 10,129 / 3,037. Shared words are kept and labelled, as asked.

Control set (CONTROLS_S9: 1,000 uppercase 200-bp windows per haplotype, 338,177 words; discover 3.9 minutes): 308,113 words pass as
single-copy controls in their own haplotype (91 %), 30,064 are rejected; 46,111 control words also occur in the other haplotype
(labelled; this matters for F1 reads, not for Gar fish). The W25 pilot kept 365,289 of 400,000 sampled control words (91 %) on the Gar file.

Whole reference side of the pilot, wall time: target tables 1 min, one scan pass 5.5 min, miR-430 sets about 15 min (each reloads the
cache, about 1 to 3.5 min per set), 5S Gar 18.4 min, 5S Mac 14.6 min, controls 3.9 min: about 1 hour, against the 4-hour step limit.
Most of that is not scanning: the large tables are built under memory pressure. Files: `...\pilot_5S_miR430_2026-11-29\reference_side\`
(`COMPARE_*.tsv`, `SUMMARY_sets.tsv` and `TIMING.tsv` for part 2, one folder per set, two logs in the pilot folder).

**Read-count side: PREPARED, NOT RUN.** `python pilot\pilot_5S_miR430.py reads` prints the plan and refuses to count. It waits for the
coordinator's go and for a FASTQ / BAM route for the 30 CRAMs. Expected comparison table (per fish against
`...\W25_miR430_blocks\RESULTS\MIR430_COPY_NUMBER_kmer_30fish.tsv`): control depth (W25 median 5.8, range 4.3-12.8), hairpins from
junction words (median 740, range 206-1,386), from hairpin words (median 992), units from spacer words (median 262), correlations over
fish (W25: junction vs spacer r = 0.89). 5S has no prior read counts (L04 not run): a first measurement, assembly stays primary.

## A7. Registry path (verified, not edited)

- On disk: `D:\5S_kmer_pilot_2026-11-28` exists; `D:\_WL_5S_2026-11-28` does not.
- Row WL01 of `F:\data\_REGISTRIES\WORKLANES.tsv`, column `folder`: `D:\_WL_5S_2026-11-28`; column `note`: `folder was D:\5S_kmer_pilot_2026-11-28 until renamed`.
- Corrected text: `folder` = `D:\5S_kmer_pilot_2026-11-28`; `note` = `folder not renamed: still D:\5S_kmer_pilot_2026-11-28 (checked 2026-11-29); planned name D:\_WL_5S_2026-11-28`.
- The lane's own scripts hold the old path (`LANE = "D:/5S_kmer_pilot_2026-11-28/..."`), so renaming the folder would break them.

## A8. HOG / clade markers

The engine has no grouping code. Groups arrive as `level:<name>` columns of the target table (frozen assignments of lane L08) and are
part of the panel version. F-C08 interface unchanged; added for it: `haplotype`, `context`, `panel_version`, per-haplotype columns.

## A9. Tests and commands

`cd code; python -m unittest discover -s tests -v -b` : **Ran 78 tests in 225.256s, OK** (16:45, current code; earlier runs 175-180 s).

Time budgets (author's rule of 2026-11-29: test file <= 5 min, real step <= 4 h, statistical step < 20 min):
- Tests: both files together 3 min to 3 min 45 s on this loaded machine. Inside the limit, with little margin for `test_nkmer.py`.
- Leave-copy-out + panel-size sweeps (two samples) + error and variant dropout on the fixture: about 1.5 minutes together.
- Reference-side pass: 5.5 minutes measured (limit 4 hours).
- One fish, about 10 Gb of reads: about 45 minutes through the pure-Python BAM reader, 10 to 25 minutes from FASTQ (arithmetic from
  the measured 4 and 7-18 Mb/s; not run). 30 fish = 5 to 22 hours: more than one 4-hour step, so batches of about 5 fish (BAM) or
  10 fish (FASTQ) per step; the checkpoint is one cache store per fish.
`python nkmer_cli.py` : SELF-TEST PASS (same table as section 4; values unchanged within 0.03).
New tests (26, `tests\test_addendum1.py`): TestCombinedReferenceHaplotypes 7, TestRegionsAndValidation 6, TestMixtureGate 3,
TestBamReaderAndReadPolicy 7, TestCacheIdentity 3. The 52 earlier tests were adapted where a column or rule changed
(`n_tracts_specific`, region rule, BAM error type) and still pass.

## A10. Limits (current)

1. k <= 32. 2. Regions are anchored on one copy; `region_block_bp` is a proposal. 3. GC matching uses the k-mer GC count.
4. Mixture: at most 60 copies per group, unweighted least squares on marker patterns, no interval; it is never run on a group it cannot identify.
5. The pure-Python BAM path is slow (about 4 Mb/s end to end here); no CRAM. 6. Base-quality masking was tested on synthetic qualities only.
7. The pilot's 5S classes (5S_FULL / 5S_PARTIAL / 5S_SAT from L01 `integrity` and `repeat_context`) are my mapping, not approved.
8. Pairwise separation rows are not written above 200,000 pairs of groups (large copy-level sets); the nearest competitor still is.
9. Discover on tens of thousands of copies needs about 3 GB; this machine had under 1 GB free during the pilot.
10. Not done: two-fish comparison table, held-out discovery / validation partitions on real data, multi-k panel comparison on real data.

## A11. Open decisions

1. Region size (`region_block_bp` 150) and number of regions for RESOLVED / NOT_DETECTED (3): proposals; choose from the sweep on real reads.
2. Read policy for production: base-quality threshold (pilots: none), duplicates kept (W25) or dropped, pair policy.
3. CRAM route for the 30 fish: Galaxy, or samtools under WSL (needs your go). Then the coordinator's go for the read side of the pilot.
4. miR-430 array start: 1,442,993 (W25) or 1,442,985 (first annotated precursor).
5. Background for each panel: "own" by default; a Gar cohort panel should be built with `--background Gar` (then the 36 shared hairpin words count).
6. 5S class mapping for the engine tables (lane L03 owns the junction panels; this pilot only used the L01 copies).
7. k = 35: needed or not (cost in A5).
8. Earlier decisions 2 (remaining proposal thresholds), 4 (zero-count controls), 7 (method card), 8 (who validates a cache batch) stay open.
