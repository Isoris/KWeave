"""kweave_measure: the KWeave measurement line (ported in WL142 MS25 from lanes WL57 `kweave02` and WL58 `kweave03`-`kweave11`,
then WL59, WL04, WL38, L130 and the k-mer side of WL01).

Modules ported from the lanes (method unchanged; lane imports replaced by package imports; lane adapters dropped):
    estimate, identifiability, calibration              WL57 (KW01 / KW02): unit dosage, region bootstrap, keyed cell seeds,
                                                        marker multiplicity matrix and identifiability, calibration grid
    evidence, crossinfo, repconfig, schemas             WL58 phase A: multi-marker evidence, cross-information (NOT FOR
                                                        RELEASE), configuration relationship primitives
    sufficiency, sufficiency2, sufficiency3, b01,       WL58 phases A-B3.3: sampling sufficiency (empirical primary,
    phaseb, b32, empirical, definitions                 author decision 7 Dec 2026)
    w1, w11, w2, w21                                    WL58 W0-W2.1: per-copy precision, wild cluster bootstrap, group
                                                        partitions, adjacency-aware residual tests
    formula, htmlreport                                 WL58 W3.1: formula interface and the self-contained HTML report
New in the port:
    defaults        reviewer-proof defaults (PORT_RULES rule 11): sampling statement, family / group spread, events,
                    control spread, dependency class, confounders, normalisation and depth comments
    controls        controls that run by default: inventory, gate ids, NOT_RUN / NOT_APPLICABLE states
    tables          interface tables (unit table, measurement table, word incidence) replacing the lane adapters
    cli             `nkmer_cli.py measure <command>` (see MANUAL "Measurement line")

Release policy kept from the v0.2 specification (KWeave REVIEW 2.3 reason 1): power and cross-information outputs are
written with release_state 'NOT FOR RELEASE' unless a calibration of record is passed (`--calibration`, a file written
by `measure calibrate` on the user's own data). No calibration numbers are shipped with the tool.
Estimates are copy equivalents (dosage relative to the reference), never copy numbers.
"""
MEASURE_VERSION = "0.1.0"
