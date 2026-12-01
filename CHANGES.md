# CHANGES: KWeave

Each entry = one sync from the WL12 lanes (`tools/sync_from_lanes.py`). File-by-file provenance with sha256: `SYNC_MANIFEST.tsv`.
The code is copied unchanged; nothing in `lanes/` is edited in this repository.

## 2026-12-01: initial snapshot

- Packages: `nkmer` 0.3.0 (L09, with `pilot/` and `target_definitions/`), `aamultik` (L07, with `otosynteny/`).
- Left out: L07 `fixture/real_1to1_regression.faa` and `real_1to1_regression_pairs.tsv` (protein sequences of the
  unpublished assemblies), caches, RESULTS.
- `docs/dev_evidence/`: 10 small evidence files (receipts, L07 control tables) + `INDEX.md`; L09 cohort reports not copied.
- Tests run from this copy: `docs/TEST_RESULTS_2026-12-01.tsv`.
