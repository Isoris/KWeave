# KWeave dev/calibration: mechanism classifier per low call (E08) - prototype, [EXPERIMENTAL]

Built 22 Dec 2026 for WL174 workline D2 (Tier M). New code only: nothing in `lanes/L09_nucleotide_kmer_engine/code/nkmer`
is imported or changed. Python 3.11, numpy, pandas; no other dependency.

## What it does

Input: an **observation table**, one row per low call (fish x copy cell with share found < 0.2 and relative dosage < 0.35
on a readable copy), with the evidence of the other calibration tiers already joined (closed vocabularies, see
`reasons.VOCAB`; missing evidence is an explicit token, never NaN, except the numeric columns):

| column | from | values |
|---|---|---|
| `pattern_class` | B1 (E04 divergence vs dosage) | b_subset_regions, a_uniform_near_zero, a_proportional_reduced, unresolved_heterogeneous, unresolved_few_reference_fish |
| `mac_recovery` | B1 | recovered, not_recovered, not_measurable |
| `depth_class` | WL155 depth table | intermediate, reads_missing, unique_reads_present, not_available |
| `inheritance` | B2 | yes, no, not_testable |
| `fish_quality_flag`, `locus_vs_fish` | B2 / A2 | ok, coverage_problem, burden_outlier; locus_effect, fish_effect, shared_pattern, not_testable |
| `deletion_support` | B3 (independent DELLY breakpoints + depth) | supported_hom, supported_het, breakpoint_only, reference_0_0, not_genotyped, no_call |
| `a2_support`, `a2_expected_low_upper95_per_cell` | A2 (E01 + E03 per copy) | supported, insufficient; number |
| `a3_p_low_ctrl`, `a3_p_low_sampling` | A3 (per cell P(low | stable)) | numbers |
| `c2_support`, `c2_p_ge1_technical` | C2 (E07 per cluster) | supported, insufficient, not_assessed; number |
| `unique_word_share` | copy-level words_single / words_all (C2's paralogue-similarity proxy) | number |
| `copy_low_fish` | number of fish low at the copy | number |
| `d1_correspondence_state` | D1 (CopyWeave calibration state of the cluster pair), where available | text |

Output per cell (`states.assign_states`):

1. **candidate reasons**, ordered (supported > candidate > uncalibrated > informational), each with its rule id and an
   evidence tag that names the workline and statistic; the brief's vocabulary: physical deletion, heritable variation,
   local sequence divergence, dosage reduction, whole-copy divergence candidate, physical deletion candidate without
   breakpoint evidence, marker polymorphism, coverage / quality problem, sampling-compatible, genome-wide burden,
   paralogue competition (always tagged `uncalibrated {Tier C1 simulation pending}`), cluster aggregation artefact,
   threshold edge, and `unresolved mechanism` when no mechanism rule fires;
2. `not_testable_reasons`: the brief's reasons this prototype cannot evaluate, with the missing input in braces
   (gene conversion / marker reassignment; recovery in a haplotype-resolved assembly; alternative Gar alleles);
3. **one state**: `DELETION_SUPPORTED`, `DIVERGED_INHERITED`, `INSUFFICIENT_CALIBRATION_SUPPORT`,
   `NOT_DETECTED_TECHNICAL`, `PARALOGUE_AMBIGUOUS`, `UNRESOLVED_MECHANISM`, with `state_rule` and `state_reason`
   (the evidence in braces);
4. `states.rules_table()`: the state and reason rules as one frame (condition text, columns read, maturity), so the
   TSV written beside a run is the audit trail of the code;
5. `states.shuffle_null(df, n_rep, seed=20261222, groups)`: every evidence column permuted independently across
   cells, states re-assigned, observed vs null mean / 2.5 / 97.5 percentiles per subset and state.

## Rules (first match wins)

| order | state | condition |
|---|---|---|
| S01 | DELETION_SUPPORTED | B3 supported_hom; or supported_het and the pattern is compatible (all near zero, subset, or reads missing). Het with a proportional pattern is NOT deletion-supported (a het deletion explains dosage 0.5, not < 0.35) |
| S02 | DIVERGED_INHERITED | subset pattern (or all near zero with unique reads present), Mac words not recovered, inheritance yes |
| S03 | INSUFFICIENT_CALIBRATION_SUPPORT | A2 copy outside the control range, or B1 fewer than 6 reference fish |
| S04 | NOT_DETECTED_TECHNICAL | fish coverage flag or P(low | stable) > 0.01, inheritance not yes, pattern not subset (an upper-bound label: A2 found no excess of real low cells in the flagged fish) |
| S05 | PARALOGUE_AMBIGUOUS | unique-word share < 0.65 and a pattern that paralogue read competition can make (not proportional, not all-near-zero with reads missing); uncalibrated |
| S06 | UNRESOLVED_MECHANISM | the rest |

Wording rule: no output ever contains "absent", "lost", "loss", "missing copy" or "evolutionarily" (`reasons.check_wording`,
tested). `not detected != absent != evolutionarily lost != correspondence unresolved`.

## Use

```
import sys; sys.path.insert(0, "<repo>/dev")
from calibration import reasons, states
res = states.assign_states(obs)            # obs: pandas frame, columns as above
rules = states.rules_table()
null = states.shuffle_null(obs, n_rep=200, groups={"TRIM16like": obs.trim16like_cell})
```

The lane loader that builds the observation table from the WL174 worklines is lane code
(`F:/data/_WL174_copy_calibration_tiers_2026-12-22/D2/code/d2_build_obs.py`), not part of this module: it maps the
upstream wordings to the vocabularies once and pads fish ids (CGA69 -> CGA069).

Tests: `python -B -m unittest discover -s dev/calibration/tests -t dev/calibration/tests` from the repository folder
(13 tests, about 10 s; POS- planted cells per state, NEG- refusals, wording guard, rule table vs code, null reproducibility).

## Limits (why the maturity is [EXPERIMENTAL])

- The thresholds (0.01 for a technical state, 0.65 unique-word share, 2 fish for a one-off, 0.5 for aggregation) are
  chosen constants from the WL174 worklines on one cohort, not validated on independent data.
- `PARALOGUE_AMBIGUOUS` has no measured error rate until Tier C1 (simulation) reports.
- Divergence and partial deletion are separated only when B3 has an independent concordant deletion call; DELLY misses
  most events in clusters (B3: 73.5 % of cluster low calls have no overlapping DEL), so `UNRESOLVED_MECHANISM` holds
  cells whose mechanism is probably one of the two.
- Inheritance is testable in 42 % of the cells (families of 3); the per-copy pooled test (P1) is not consumed here.
- The module reads the layers; it does not recompute them, so a change upstream changes the states without a warning
  beyond the vocabulary check.

Promotion into `nkmer` is specified in the D2 result (RESULT_D2_2026-12-22.md, section "spec lines").
