<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-white.png">
    <img src="docs/assets/logo-transparent.png" alt="KWeave: K-mer analysis and copy dosage" width="450">
  </picture>
</p>

<!-- WEAVE:BADGES -->
<p align="center">
<a href="LICENSE"><img alt="licence: MIT" src="https://img.shields.io/badge/licence-MIT-blue"></a>
<a href="CHANGES.md"><img alt="version: 0.1.1-pre" src="https://img.shields.io/badge/version-0.1.1--pre-informational"></a>
<img alt="status: pre-release" src="https://img.shields.io/badge/status-pre--release-orange">
<a href="https://doi.org/10.5281/zenodo.24755047"><img alt="DOI: 10.5281/zenodo.24755047" src="https://img.shields.io/badge/DOI-10.5281/zenodo.24755047-1682D4"></a>
</p>

<p align="center"><sub>Part of the Weave toolkit: <a href="https://github.com/Isoris/ArchWeave">ArchWeave</a> · <a href="https://github.com/Isoris/CopyWeave">CopyWeave</a> · <a href="https://github.com/Isoris/HOGweave">HOGweave</a> · <b>KWeave</b> · <a href="https://github.com/Isoris/NameWeave">NameWeave</a> · <a href="https://github.com/Isoris/ScanWeave">ScanWeave</a> · <a href="https://github.com/Isoris/WeaveSuite">WeaveSuite</a></sub></p>


# KWeave

*K-mer analysis and copy dosage.*

<!-- DOI:BEGIN -->
**Citation and archive.** Version 0.1.1-pre was published on Zenodo on 2026-12-03: version DOI `10.5281/zenodo.24764871`, concept DOI `10.5281/zenodo.24755047` (all versions). The deposited archive was built from commit 79f366d. Citation metadata: `CITATION.cff`; Zenodo metadata: `.zenodo.json` and `docs/zenodo/`.
<!-- DOI:END -->

<!-- BRANCH:BEGIN -->
**Branch `feat/wl142-cram-gate-2026-12-18` (not released).** `nkmer` 0.4.4 (`nkmer.__version__`; the one version
of README, SPEC, MANUAL, INTERFACE and CHANGES): result state per fish x target (with "not found" as a state of its own),
default follow-up of low rows (command `followup`), CC-aware report, exports for GWAS / QTL / breeding analyses (with a
registered family membership: `export --family-membership`), the gate table from stored counts (command `gate`,
computes C11-C18), CRAM counting through a native samtools (`dosage --cram`), cross-haplotype shared words
(`crosshap`), one maturity label per key (`docs/MATURITY.tsv`). Read `SPEC.md` (rules), `MANUAL.md` (how to run),
`INTERFACE.md` (files, identifiers, coordinates), `CHANGES.md` (compatibility), `docs/REVIEW_2026-12-08.md` (review).
The files named in `REPO_ONLY` of `tools/sync_from_lanes.py` are written in this repository; the other files under
`lanes/` are lane copies. The snapshot note at the end dates from the sync of 8 Dec; since then the `nkmer` code has been
written in this repository (fix rounds of 12 and 17 Dec, crosshap, this branch): this branch is the newest code.
<!-- BRANCH:END -->

**KWeave = "Multi-k similarity, containment and diagnostic marker discovery".**

An independent sequence-analysis command-line tool that HOGweave and the population read analysis (CRAM k-mers) both reuse.
Two engines: `nkmer` (nucleotide k-mers: spectra, marker incidence, read-count dosage) and `aamultik` (amino-acid multi-k,
k = 2-8, protein / domain similarity). Unpublished research code.

**What it is not.** A k-mer score is a sequence-similarity or containment measure: it does not establish orthology, and a
graph edge built from it is a similarity edge. KWeave does not group gene copies (HOGweave does; `nkmer` consumes frozen
groups). It is not a read mapper or a variant caller.

| Tool | Purpose |
|---|---|
| SatChain | Satellite DNA architecture |
| HOGweave | OG/HOG integration, copy recovery and physical cluster characterization |
| KWeave | Multi-k similarity, containment and diagnostic marker discovery |

## Method in pictures

![Words that mark one ancestral gene](docs/method_figures/method_tree_words.png)

Explanation, numbers and limits: [docs/method_figures](docs/method_figures/README.md).

## Layout

| path | role |
|---|---|
| `lanes/<lane folder>/code/` | one package per lane, copied unchanged from `F:\data\_WL_GFC_SD_closure_2026-11-29\<lane folder>\code\` |
| `tools/sync_from_lanes.py` | the copy step: one table (lane -> destination, include / exclude), `--dry-run`, writes `SYNC_MANIFEST.tsv` |
| `tests/run_package_tests.py` | runs each package's own test command in its folder, one at a time; writes `docs/TEST_RESULTS_<date>.tsv` |
| `SYNC_MANIFEST.tsv` | every copied file: source path, repo path, sha256, source mtime, lane, package version, note |
| `docs/` | `ABSOLUTE_PATHS.md`, `PRE_PUBLICATION_CHECK.md`, `TEST_RESULTS_<date>.tsv` |
| `docs/dev_evidence/` | evidence of each development step (author rule, 1 Dec 2026): receipts and control tables, each under 1 MB, copied by the sync; figures listed by lane path in `INDEX.md`; L09 cohort reports and CC tables (population results with sample ids) not copied |

Why `lanes/<lane folder>/code/`: it is the layout of the lanes, so every `sys.path` line that goes up from a file
(`os.path.dirname(...)`) and every `unittest discover -s tests` works without editing a line. HOGweave's L08 tests look for
`aamultik` in a sibling lane folder named `L07_multik_protein_matcher/code`; the same name is kept here. Package and module
names are unchanged.

## Components

State is copied from the lane receipts and ledger (`LEDGER.tsv` of WL12); nothing here is upgraded.

| package | lane of origin | version | what it does | state (from the receipts) |
|---|---|---|---|---|
| `nkmer` (+ `nkmer_cli.py`, `pilot/`, `target_definitions/`) | L09 nucleotide k-mer engine | 0.4.4 on this branch (0.3.0 in the lane) | shared nucleotide k-mer engine: spectra, marker incidence, read-count dosage; count cache; off-target and exclusion screen; GC-matched controls and control gate; resolvability per level; CRAM / BAM source with region-first and bait extraction; MAPQ bins (1 Dec) | tested on fixtures (lane: 188 tests, one file at a time); H regression on 3 cached fish; 30-fish cohort count (F-C07c, outputs on D:, check data); no population run of record |
| `aamultik` (+ `multik.py`, `otosynteny/`, `oto.py`, `tools/`) | L07 multi-k protein matcher | no version string | multi-k (k = 2-8) amino-acid protein / domain matcher; legacy distinct-set J4 kept as a regression-tested mode; one-to-one synteny position measure (`otosynteny`) | implemented and tested on fixtures (lane: 106 tests); `otosynteny` run on the real one-to-one pairs (lane results); thresholds are proposals (author decisions D1-D8 open) |

## Tests

Each package keeps its own tests and is tested from its own folder (commands from the lanes' `RESUME_STATE.md`):

```text
cd lanes/L07_multik_protein_matcher/code    python -B -m unittest discover -s tests
cd lanes/L09_nucleotide_kmer_engine/code    PYTHONDONTWRITEBYTECODE=1 python -B -W ignore -m unittest discover -s tests -b
                                            (the lane runs it one file at a time: -p test_<name>.py; over 5 min in total)
```

The `nkmer` test files (pytest, one process per file, each under 5 min): `python -B tests/run_package_tests.py L09s`
runs the group listed in the runner (a subset); the full package is every `tests/test_*.py` file of the L09 folder, run
one file per process.

Or both lanes, one after the other: `python -B tests/run_package_tests.py L07 L09`.

**Current test count: the newest `docs/TEST_RESULTS_<date>.tsv` (`docs/TEST_RESULTS_2026-12-18.tsv`).** Older counts
are history, each for the code and file set of its date: 2026-12-01 (`test_nkmer` only, 52), 2026-12-08 (175 = the 9
files of the L09s group then), 2026-12-17 (510 = the full package then, CHANGES). They are not in conflict: they count
different file sets at different dates.

## Inputs expected

Python 3.11 with numpy, pandas, scipy (result states), pytest (tests) (L09 pilots also matplotlib and psutil; no
external k-mer counter: `nkmer` has its own BGZF / BAM reader; `samtools` on PATH for `dosage --cram`, see MANUAL
section 3.2). No package is installed and there is no requirements file: run the scripts from their folder. Paths of
the reference, exclusion BED and cache come from `nkmer_paths.json` when no argument is given: on a new machine copy
`nkmer_paths.template.json` (and `multik_paths.template.json` for `aamultik`) and fill it (MANUAL section 14). The
production pilots read fClaHyb v1.0.1 / v1.0.2 FASTA and the population CRAMs from the author's disks.

## Limits

- **Not portable yet**: 109 lines in 23 files hold absolute paths (`F:\`, `D:\`, `/mnt/d/`), listed in
  `docs/ABSOLUTE_PATHS.md`, most in `pilot/` and `nkmer_paths.json`.
- `aamultik/legacy.py` and `test_legacy_regression.py` / `test_sixframe.py` read older lane scripts by absolute path.
- The real one-to-one regression fixture of L07 (`fixture/real_1to1_regression*.{faa,tsv}`: protein sequences of the
  unpublished assemblies) is left out; see `docs/PRE_PUBLICATION_CHECK.md`.
- Sample identifiers of three hatchery fish appear in L09 pilot scripts and tests (listed in the pre-publication check).

## Provenance

Lanes L07 and L09 of WL12 (`F:\data\_WL_GFC_SD_closure_2026-11-29\`), written 29 Nov - 1 Dec 2026; receipts in each lane
folder (`RECEIPT_*.md`, `RESULTS\RECEIPT_*.md`). Name fixed by the author on 1 Dec 2026. Licence: MIT (`LICENSE`), as SatChain.

## Snapshot provenance

<!-- SYNC:BEGIN (written by tools/sync_from_lanes.py) -->
> **Snapshot.** This repository is a snapshot of the WL12 lane code taken on 2026-12-08 02:52 by `tools/sync_from_lanes.py`. The lanes under `F:\data\_WL_GFC_SD_closure_2026-11-29\` stay the working copies until the author decides otherwise. File-by-file provenance: `SYNC_MANIFEST.tsv`.
> **L09: snapshot taken while a fix round (or its verification) was running: resync before use (code changed after the last status file).**
<!-- SYNC:END -->
