"""Control gate of a production call (author decision of 2026-11-30: "we need every control").

Every control that the specifications list or that an earlier analysis ran is REQUIRED. A production call records
each of them in a ControlLedger as RUN (with where its result is: required) or NOT_TESTED (with the reason: e.g. no
long reads for this fish). Fix round F-C07c: check_gate() raises ControlGateError for every required control that is
missing, NOT_TESTED without being allow-listed (Settings.gate_allow_not_tested, empty by default), or FAILED its pass
rule; the pass rule of each control with one (GATE_RULES) is evaluated by the ledger itself, cell by cell, from the
cell values the call gives; a fixture result is never RUN for a real fish; a call without a reference binding fails.
gate_table() returns the same verdicts as a table without raising. Nothing is skipped silently. fish_report() is the per-fish production call for a frozen panel: it runs the controls that
belong to every call (all available control sets side by side with their agreement, both zero rules, NEG- control
splits, the held-out half, NEG- absent words, bootstrap of the denominator, GC-class support, normalisation
diagnostics) and takes the separate control steps (read-policy grid, MAPQ, parity, hold-out designs, spikes, long
reads) as ledger entries from the caller.
Pass rules where a control is pass / fail follow the per-cell rule of the worker rules: every POS- cell alone
>= 0.80 recovered, every NEG- category alone <= 0.05 called; never pooled.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .controlsets import neg_control_rows, neg_absent_row
from .normalise import compare_control_sets
from .panel import panel_dosage

POS_MIN, NEG_MAX = 0.80, 0.05

# id, control, required by, engine function, fixture test, in every production call?, pass rule
REQUIRED_CONTROLS = [
    ("C01", "all available control sets side by side + per-fish agreement", "author 2026-11-30; L17 R14",
     "gate.fish_report / panel.panel_dosage / normalise.compare_control_sets", "test_fc07b_controls::test_two_control_sets_side_by_side...; test_fc07b_gate", True,
     "reported (ratio and difference per fish); a single set only with the reason in every row"),
    ("C02", "both zero rules in every row", "W25 05_copy_number_kmer.py:37-38,47-48; L17 R02; closure note 39",
     "panel.panel_dosage (estimate_zeros_kept / estimate_zeros_excluded)", "test_fc07b_gate::test_R02_both_zero_rules", True, "reported, both named"),
    ("C03", "NEG- control-to-control ratios (noise floor of a ratio in this fish)", "U1d 05_estimates.py:95-101; L17 R09",
     "controlsets.neg_control_rows", "test_fc07b_gate::test_NEG_rows", True, "NEG-: each part within +-20 % of 1 is the earlier noise floor; reported per part"),
    ("C04", "held-out controls (half of the control words against depth from the other half)", "spec 05 section 3.4; L16 holdout_controls.py",
     "controlsets.neg_control_rows(parts=2); dosage CONTROL_HOLDOUT", "test_nkmer::test_holdout_controls_check_the_normaliser; test_fc07b_gate::test_NEG_rows", True,
     "NEG-: each half within +-20 % of 1 (expected 1.0), judged per half and per control set"),
    ("C05", "NEG- absent sequence (words not in the reference)", "spec 05 section 3.1 NEGATIVE; W35 NEG-shuffled; L16 make_neg.py",
     "controlsets.neg_absent_row", "test_nkmer::test_NEG_shuffled_kmers_are_not_found; test_fc07b_gate::test_NEG_rows", True,
     "NEG-: share of words seen <= 0.05"),
    ("C06", "bootstrap dispersion of the denominator", "L17 R10; spec 29 section 5 (dispersion, not CI)",
     "panel.panel_dosage(n_boot, control groups); depth.estimate_depth", "test_fc07b_depth_mechanics::test_tables_name...; test_fc07b_gate", True, "reported (2.5-97.5 %)"),
    ("C07", "GC-class support of the target words per control set (flag, never borrow silently)", "L17 R03; spec 05 section 3.4",
     "normalise.class_support (third table of panel_dosage)", "test_fc07b_controls::test_two_control_sets...", True, "flag GC_CLASS_BELOW_MIN_CONTROLS"),
    ("C08", "per-fish normalisation diagnostics (control depth by GC class, CV, zero share, word survival)", "coordinator 2026-11-30; L17 R15",
     "normalise.gc_diagnostics; controlsets.kmer_survival", "test_fc07b_depth_mechanics::test_tables_name...", True, "reported"),
    ("C09", "duplicates in / out, identical for target and control", "author decisions 2026-11-29 (K-mer engine); L17 (two estimators differed)",
     "stream.scan_records (ReadPolicy.require_flags)", "test_fc07b_stream::test_POS_duplicates_in_equals_nondup_plus_duponly...", False, "additivity exact; reported side by side"),
    ("C10", "base-quality policies Q0 / Q20 / Q25 / Q30, same masking for target and control", "author decisions 2026-11-29",
     "stream.scan_records; readers.mask_low_quality", "test_fc07b_stream::test_POS_quality_masking_is_identical...", False, "reported side by side"),
    ("C11", "MAPQ 0 included / excluded / >= 20 side by side: k-mer rows need two columns (all records + MAPQ >= 20; decision "
            "WL70-Q2-C11-third-column, 8 Dec 2026), rows of other methods (depth) need all three", "U1b bedcov.sh:14-15; W35 05_k6_depth_dosage.py; L17 R05",
     "depth.DepthAccumulator / estimate_depth; gate_controls.mapq_side_by_side / mapq_status", "test_fc07b_depth::test_POS_planted_copy_number...; "
     "test_wl70_c11_c19::test_C11_*", False, "reported side by side (RUN when the required columns exist for the target)"),
    ("C12", "k-mer and depth estimates per fish in one table", "spec 29 section 3 (K6) and section 6 (X006)",
     "depth.kmer_depth_table", "test_fc07b_depth_cells::test_POS_collapsed_reference...", False, "reported; bias and dispersion, no forced agreement; unlike units refused"),
    ("C13", "region-versus-full parity", "author 2026-11-30; U1d parity on 3 fish; L17 R13",
     "validation.region_parity; regions.censor_outside_slice", "test_fc07b_stream::test_POS_NEG_region_parity...; test_fc07b_gate::test_R13_a_word_outside_the_slice_is_censored_not_zero", False,
     "PROPOSAL: >= 0.99 of every word-class count and < 1 % change of every estimate (author decides)"),
    ("C14", "POS- synthetic spikes at known copy number", "spec 05 section 5 (simulation); M129 K2 spikes; worker rules (per cell)",
     "fixture.simulate_reads; fixture_depth.ArrayWorld", "test_nkmer::test_POS_spike_ins...; test_fc07b_depth::test_POS_planted_copy_number...", False,
     "POS-: each cell alone within the stated tolerance (>= 0.80 of cells is NOT pooled: every cell must pass)"),
    ("C15", "leave-copy-out", "spec 31 section 4", "validation.leave_copy_out", "test_addendum1::test_leave_copy_out", False, "reported per copy"),
    ("C16", "leave-group-out", "spec 31 section 4; 5S request R3", "validation.leave_group_out", "test_fc07b_panel::TestGroupHoldOut", False, "reported per group"),
    ("C17", "leave-lineage-out (HOG / clade panels)", "spec 31 section 4", "validation.leave_lineage_out", "test_fc07b_panel::test_leave_lineage_out...", False,
     "reported per lineage; a group that cannot be rebuilt gets no number"),
    ("C18", "control exclusion masks and word filters as recorded filters", "U1b 01_make_regions.py:37-56; W36; L17 R06 / R07",
     "controlsets.filter_control_intervals; build_gene_controlset (meta.filters)", "test_fc07b_gate::test_R06_exclusions...", False, "recorded in the control-set manifest"),
    ("C19", "F1 long-read check with Mac-free words", "U1d 05_estimates.py:10-11,54,134-140; spec 05 section 5; L17 R11",
     "PREPARED: markers ref_count@<haplotype> columns give the word filter; no long-read run in this round", "(none)", False,
     "reported against the assembled count; NOT_TESTED where no long reads exist"),
]
_COLS = ["control_id", "control", "required_by", "function", "fixture_test", "in_every_production_call", "pass_rule"]


def control_matrix() -> pd.DataFrame:
    return pd.DataFrame(REQUIRED_CONTROLS, columns=_COLS)


class ControlGateError(RuntimeError):
    pass


# Pass rules the GATE evaluates itself, per cell (fix round F-C07c, review D1): the caller gives the cell values, never a
# verdict. Controls not listed here are "reported" controls: RUN needs an evidence path, there is no pass / fail.
#   ratio_within  every cell value within +-tol of 1 (NEG- control-to-control ratios; each part alone)
#   share_max     every NEG- category alone: called / tested <= NEG_MAX
#   pos_min       every POS- cell alone: recovered >= POS_MIN
#   parity        every cell: share of counts recovered >= 0.99 and |relative change| < 0.01 (decision 11)
NEG_RATIO_TOL = 0.20
PARITY_MIN_RECOVERED, PARITY_MAX_CHANGE = 0.99, 0.01
GATE_RULES = {"C03": "ratio_within", "C04": "ratio_within", "C05": "share_max", "C13": "parity", "C14": "pos_min"}
# controls computed from the counting pass itself (control sets, NEG- split, held-out controls, NEG- absent words): they
# must have RUN for a PASS call; an allow-list of NOT_TESTED never replaces them (WL142 verify fix 5, 18 Dec 2026)
MIN_RUN_CONTROLS = ("C01", "C03", "C04", "C05")
_FIXTURE_WORDS = ("fixture", "synthetic", "simulated", "test_")


def _cell_pass(rule, c):
    """(pass bool, text) of one cell under one rule. Missing values never pass."""
    if rule == "ratio_within":
        v = float(c.get("value", np.nan))
        return bool(np.isfinite(v) and abs(v - 1.0) <= NEG_RATIO_TOL), f"{v:.4f} (1 +- {NEG_RATIO_TOL:g})"
    if rule == "share_max":
        called, tested = c.get("called"), c.get("tested")
        if called is None or tested is None or not tested:
            return False, "called / tested missing"
        s = float(called) / float(tested)
        return bool(s <= NEG_MAX), f"{int(called)}/{int(tested)} = {s:.4f} (<= {NEG_MAX:g})"
    if rule == "pos_min":
        v = float(c.get("value", np.nan))
        return bool(np.isfinite(v) and v >= POS_MIN), f"{v:.4f} (>= {POS_MIN:g})"
    if rule == "parity":
        r, d = float(c.get("recovered", np.nan)), float(c.get("change", np.nan))
        ok = np.isfinite(r) and np.isfinite(d) and r >= PARITY_MIN_RECOVERED and abs(d) < PARITY_MAX_CHANGE
        return bool(ok), f"recovered {r:.4f} (>= {PARITY_MIN_RECOVERED:g}), change {d:+.4f} (< {PARITY_MAX_CHANGE:g})"
    raise KeyError(rule)


class ControlLedger:
    """What happened to each required control in one production call.

    run(id, where, summary, cells)  where = evidence path (required); cells = per-cell values for a control with a pass
                                    rule (GATE_RULES): the ledger evaluates each cell itself and records PASS / FAIL.
    not_tested(id, reason)          a reason is required; check_gate still FAILS unless the id is allow-listed.
    real_fish=True                  a fixture / synthetic result is never recorded as RUN (it is TESTED, not run on the
                                    reads of this fish): declare it not_tested(id, "fixture only: ...")."""

    def __init__(self, sample="", target="", real_fish=True):
        self.sample, self.target, self.rows, self.real_fish = sample, target, {}, bool(real_fish)
        self.reference_binding = None

    def bind_reference(self, panel_reference_sha256, approved_reference_sha256, assembly_version):
        if not (panel_reference_sha256 and approved_reference_sha256 and str(assembly_version).strip()):
            raise ControlGateError("reference binding needs the panel's reference sha256, the approved reference sha256 and "
                                   "the assembly version label")
        if panel_reference_sha256.lower() != approved_reference_sha256.lower():
            from .panel import PanelReferenceError
            raise PanelReferenceError(f"panel built on {panel_reference_sha256[:16]}..., approved reference "
                                      f"{approved_reference_sha256[:16]}... ({assembly_version}): refused")
        self.reference_binding = dict(panel_reference_sha256=panel_reference_sha256.lower(),
                                      approved_reference_sha256=approved_reference_sha256.lower(),
                                      assembly_version=str(assembly_version))

    def run(self, control_id, where="", summary="", cells=None, evidence="real"):
        if not str(where).strip():
            raise ControlGateError(f"{control_id}: RUN needs an evidence path (where the result is); none given")
        if self.real_fish:
            txt = f"{where} {summary}".lower()
            if evidence != "real" or any(w in txt for w in _FIXTURE_WORDS):
                raise ControlGateError(f"{control_id}: a fixture / synthetic result is TESTED, never RUN for a real fish "
                                       f"({self.sample}); declare not_tested('{control_id}', 'fixture only: ...')")
        rule = GATE_RULES.get(control_id)
        detail, result = [], "REPORTED"
        if rule:
            if not cells:
                raise ControlGateError(f"{control_id} has a pass rule ({rule}); give its per-cell results (cells=[...])")
            npass = 0
            for c in cells:
                ok, txt = _cell_pass(rule, c)
                npass += ok
                detail.append(f"{c.get('cell', '?')}: {txt} {'PASS' if ok else 'FAIL'}")
            result = "PASS" if npass == len(cells) else "FAIL"
            summary = (summary + "; " if summary else "") + f"{npass} of {len(cells)} cells pass ({rule})"
        self.rows[control_id] = dict(status="RUN", where=str(where), summary=summary, reason="", result=result,
                                     n_cells=len(cells or []), cells=" | ".join(detail))

    def not_tested(self, control_id, reason):
        if not str(reason).strip():
            raise ControlGateError(f"{control_id}: NOT_TESTED needs a reason (a control is never skipped silently)")
        self.rows[control_id] = dict(status="NOT_TESTED", where="", summary="", reason=str(reason), result="NOT_TESTED",
                                     n_cells=0, cells="")

    def table(self):
        m = control_matrix()
        st = [self.rows.get(c, {}) for c in m.control_id]
        m.insert(0, "sample", self.sample)
        m.insert(1, "target", self.target)
        m["status"] = [s.get("status", "MISSING") for s in st]
        m["result"] = [s.get("result", "MISSING") for s in st]
        m["reason"] = [s.get("reason", "") for s in st]
        m["where"] = [s.get("where", "") for s in st]
        m["summary"] = [s.get("summary", "") for s in st]
        m["n_cells"] = [s.get("n_cells", 0) for s in st]
        m["cells"] = [s.get("cells", "") for s in st]
        b = self.reference_binding or {}
        m["assembly_version"] = b.get("assembly_version", "NOT_BOUND")
        return m


def gate_table(ledger: ControlLedger, allow_not_tested=None, settings=None):
    """(table with a gate_state per control, list of failures). Never raises. allow_not_tested = {control_id: reason}
    (default: Settings.gate_allow_not_tested, empty): a NOT_TESTED control fails the gate unless it is listed."""
    allow = dict(allow_not_tested if allow_not_tested is not None else (getattr(settings, "gate_allow_not_tested", None) or {}))
    t = ledger.table()
    states, fails = [], []
    for r in t.itertuples():
        if r.status == "MISSING":
            s = "FAIL_MISSING"
        elif r.status == "NOT_TESTED":
            s = "ALLOWED_NOT_TESTED" if r.control_id in allow else "FAIL_NOT_TESTED"
        elif r.result == "FAIL":
            s = "FAIL_RULE"
        else:
            s = "PASS" if r.result == "PASS" else "PASS_REPORTED"
        states.append(s)
        if s.startswith("FAIL"):
            fails.append(f"{r.control_id} {s}" + (f" ({r.reason})" if r.reason else (f" ({r.cells[:160]})" if s == "FAIL_RULE" else "")))
    t["allowed_not_tested_reason"] = [allow.get(c, "") for c in t.control_id]
    t["gate_state"] = states
    if ledger.reference_binding is None:
        fails.append("REFERENCE_NOT_BOUND (panel reference sha256 / approved reference / assembly version not given)")
    # WL142 verify fix (5): an allow-list cannot make a call PASS with nothing run. The controls of MIN_RUN_CONTROLS
    # (computed from the counting pass itself) must have RUN; with no control run at all the call is NOT_ASSESSED.
    # call_gate keeps the export vocabulary (PASS / FAIL); call_note says why ("NOT_ASSESSED (no control run)").
    ran = set(t.control_id[t.status == "RUN"])
    note = ""
    if not ran:
        note = "NOT_ASSESSED (no control run)"
        fails.append(note)
    else:
        missing_min = [c for c in MIN_RUN_CONTROLS if c not in ran]
        if missing_min:
            note = "MINIMUM_CONTROLS_NOT_RUN (" + ",".join(missing_min) + " must run; an allow-list does not replace them)"
            fails.append(note)
    t["call_gate"] = "FAIL" if fails else "PASS"
    t["call_note"] = note
    return t, fails


def check_gate(ledger: ControlLedger, allow_not_tested=None, settings=None):
    """Raise ControlGateError when any required control is missing, NOT_TESTED without being allow-listed, or failed
    its per-cell pass rule, or when the call is not bound to a reference. Returns the gate table otherwise."""
    t, fails = gate_table(ledger, allow_not_tested, settings)
    if fails:
        raise ControlGateError(f"production call for {ledger.sample or '?'} / {ledger.target or '?'} fails its gate: "
                               + "; ".join(fails))
    return t


def fish_report(sample, words, counts, control_sets: dict, k=31, units=None, read_source="not declared", policy="",
                unavailable_control_sets: dict = None, absent_counts=None, n_boot=200, gc_model="class_trimmed_mean",
                gc_model_kw=None, ledger: ControlLedger = None, settings=None, panel_version="", neg_parts=5, seed=20261130,
                platform="not declared", panel_reference_sha256=None, approved_reference_sha256=None, assembly_version=""):
    """Per-fish production call for a frozen panel. control_sets = {name: (gc, counts[, groups])} = EVERY control set
    available for this reference and target; unavailable_control_sets = {name: reason}. With a single available set
    the reason of the missing one is required and is written in every row.
    panel_reference_sha256 / approved_reference_sha256 / assembly_version: the reference binding. A mismatch is refused
    at once (PanelReferenceError); without a binding the rows say NOT_BOUND and check_gate fails the call.
    Returns dict(estimates, side_by_side, neg, diagnostics, support, ledger). The caller completes the ledger with the
    separate control steps and calls check_gate(ledger)."""
    led = ledger or ControlLedger(sample, "|".join(pd.unique(words.word_class)))
    if panel_reference_sha256 or approved_reference_sha256 or str(assembly_version).strip():
        led.bind_reference(panel_reference_sha256, approved_reference_sha256, assembly_version)
    unavailable = dict(unavailable_control_sets or {})
    if len(control_sets) < 2 and not unavailable:
        raise ControlGateError("one control set only and no reason given for the other: both the genome-wide unique-word set and "
                               "the BUSCO single-copy set are of record (author, 2026-11-30); pass unavailable_control_sets={name: reason}")
    est, diag, sup = panel_dosage(words, counts, control_sets, k, units, sample, gc_model, gc_model_kw, read_source, policy, settings,
                                  n_boot, seed, panel_version=panel_version, panel_reference_sha256=panel_reference_sha256,
                                  approved_reference_sha256=approved_reference_sha256, assembly_version=assembly_version)
    note = "; ".join(f"control set {n} unavailable: {r}" for n, r in unavailable.items())
    est["control_sets_available"] = "|".join(control_sets)
    est["control_sets_unavailable"] = note
    est["platform"] = platform
    side = compare_control_sets(est, by=("sample", "target", "estimator")) if len(control_sets) >= 2 else pd.DataFrame()
    if len(control_sets) >= 2:
        led.run("C01", "side_by_side", f"{len(control_sets)} control sets: {', '.join(control_sets)}")
    else:
        led.not_tested("C01", note)
    if "estimate_zeros_excluded" in est and est.estimate_zeros_excluded.notna().any():   # F-C07c: no column when nothing was estimated
        led.run("C02", "estimates.estimate_zeros_kept / estimate_zeros_excluded")
    else:
        led.not_tested("C02", f"GC model {gc_model} has no zero rule")
    neg = []
    c03, c04 = [], []
    for name, cval in control_sets.items():
        groups = cval[2] if len(cval) > 2 else None
        kw = dict(gc_model_kw or {})
        s = neg_control_rows(cval[0], cval[1], sample, name, neg_parts, groups, gc_model, seed, **kw)
        neg.append(s)
        h = neg_control_rows(cval[0], cval[1], sample, name, 2, groups, gc_model, seed + 1, **kw)
        h["target"] = h.target.str.replace("NEG-control_split_part", "NEG-heldout_half_", regex=False)
        neg.append(h)
        c03 += [dict(cell=f"{name}|{r.target}", value=r.estimate) for r in s.itertuples()]
        c04 += [dict(cell=f"{name}|{r.target}", value=r.estimate) for r in h.itertuples()]
    led.run("C03", "neg (rows NEG-control_split_*)", "control split in %d parts per control set" % neg_parts, cells=c03)
    led.run("C04", "neg (rows NEG-heldout_half_*)", "held-out halves per control set", cells=c04)
    if absent_counts is not None:
        a = neg_absent_row(absent_counts, sample, control_depth=float(est.control_depth_global.iloc[0]))
        neg.append(a)
        led.run("C05", "neg (row NEG-absent_words)", f"share of absent words seen {float(a.share_words_seen.iloc[0]):.4f}",
                cells=[dict(cell="NEG-absent_words", called=int(a.n_words_seen.iloc[0]), tested=int(a.n_words.iloc[0]))])
    else:
        led.not_tested("C05", "no NEG- absent-word counts were given for this fish (count the NEG- word set in the same pass)")
    neg = pd.concat(neg, ignore_index=True)
    neg["read_source"], neg["policy"] = read_source, policy
    if n_boot:
        led.run("C06", "estimates.boot_lo / boot_hi", f"{n_boot} draws")
    else:
        led.not_tested("C06", "n_boot = 0 was requested")
    led.run("C07", "support")
    led.run("C08", "diagnostics")
    return dict(estimates=est, side_by_side=side, neg=neg, diagnostics=diag, support=sup, ledger=led)
