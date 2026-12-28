# dev/calibration CHANGES (this folder only; KWeave/CHANGES.md, SPEC.md, INTERFACE.md, MANUAL.md and nkmer are not edited by this workline)

## d2.1 (2026-12-22, WL174 D2, Fable)

- New dev module `dev/calibration/` (`__init__.py`, `reasons.py`, `states.py`, `tests/test_reasons_states.py`, README, this file):
  mechanism classifier per low call (E08). Observation table with closed vocabularies -> ordered candidate reasons with
  evidence tags (brief vocabulary; paralogue competition always `uncalibrated`), not-testable reasons with the missing
  input named, one state per cell (DELETION_SUPPORTED / DIVERGED_INHERITED / INSUFFICIENT_CALIBRATION_SUPPORT /
  NOT_DETECTED_TECHNICAL / PARALOGUE_AMBIGUOUS / UNRESOLVED_MECHANISM), rule table, shuffled-evidence null.
- Wording guard: no output contains "absent", "lost", "loss", "missing copy" or "evolutionarily".
- 13 tests (about 10 s). Maturity of every item: [EXPERIMENTAL].
- No released function changed; the module does not import `nkmer`.

## 22 Dec 2026 - WL174 / FM (failure-mode census)
- New `failure_modes.py` (PROTOTYPE [EXPERIMENTAL]): FM01-FM06 primary cause + contributing causes per low call, a view over
  states.py / reasons.py (imported, unchanged) plus annotation (TABLE_per_target, WL173 F1), assembly (gaps, chromosome
  ends, BISER SD) and structure (P1 arrangement-linked copies x KARYOTYPE_VECTORS, inversion boundaries) evidence.
  CLI from `dev/`: `python -m calibration.failure_modes --out <dir> [--input LOWCALL_REASONS.tsv] [--B 200]`.
- New `tests/test_failure_modes.py` (15 tests). No existing function changed.
