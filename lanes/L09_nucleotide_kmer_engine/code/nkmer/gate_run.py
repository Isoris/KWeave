"""Gate table of one fish from STORED inputs: the engine behind `nkmer_cli.py gate` (lane WL142, 18 Dec 2026).

No CRAM / BAM / FASTQ is read. The verdict of every control is given by gate.ControlLedger / gate.gate_table (the same
code as the pilots); this module only fills the ledger from tables on disk.

Which control comes from where (the command computes C11-C18; it never computes C01-C10 or C19):
  C01-C10  carried from a stored ledger (--ledger: a gate table written by gate.gate_table / fish_report, columns
           control_id, status, where, summary, reason, result, n_cells, cells; optional sample / target / policy columns
           select the rows). A carried row keeps its stored result; its `where` names the ledger file.
  C11      computed: gate_controls.mapq_side_by_side + mapq_status from --mapq-rows
  C12      computed: gate_controls.kmer_depth_one_table from --kmer-rows, --depth-rows and --c12-pair
  C13      computed: gate_controls.parity_cells from --parity (validation.region_parity rows); pass rule = parity
  C14      computed: gate_controls.composite_spike_cells from --spike-controls (control-word counts of the fish); rule pos_min
  C15-C17  computed: leave-copy-out / leave-group-out / leave-lineage-out on a catalogue rebuilt from --panel-dir
  C18      computed: gate_controls.check_filter_record from --filter-record (a gate_controls.filter_record table)
  C19      never computed (no long-read pass exists in this package): from --ledger, or declared with --not-tested
           C19=<reason>, or NOT_RUN.
Any control may also be declared NOT_TESTED with a reason (--not-tested Cxx=reason); a control computed here and also
given in the ledger or declared is refused (one source per control).

States: a control that no input reached keeps the ledger status MISSING (gate_state FAIL_MISSING); the column run_state
reads RUN only for status RUN and NOT_RUN otherwise (MISSING or NOT_TESTED). A NOT_RUN control is never PASS: it fails
the gate unless the author's allow-list (--allow-not-tested) names it AND it was declared NOT_TESTED with a reason
(gate_state ALLOWED_NOT_TESTED). The column control_source says where each row came from.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import gate, gate_controls as GC

CIDS = [f"C{i:02d}" for i in range(1, 20)]
COMPUTED_HERE = ("C11", "C12", "C13", "C14", "C15", "C16", "C17", "C18")
NEVER_COMPUTED = tuple(c for c in CIDS if c not in COMPUTED_HERE)          # C01-C10, C19
RUN, NOT_RUN = "RUN", "NOT_RUN"
KW = dict(sep="\t", index=False, lineterminator="\n")


class GateInputError(ValueError):
    pass


def read_tsv(p, **kw):
    return pd.read_csv(p, sep="\t", comment="#", **kw) if isinstance(p, (str, os.PathLike)) else p.copy()


def control_ids(spec):
    """'C01-C10,C19' -> ['C01', ..., 'C10', 'C19']."""
    out = []
    for part in str(spec).replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            a, b = (int(x.upper().lstrip("C")) for x in part.split("-", 1))
            out += [f"C{i:02d}" for i in range(a, b + 1)]
        else:
            out.append(f"C{int(part.upper().lstrip('C')):02d}")
    bad = [c for c in out if c not in CIDS]
    if bad:
        raise GateInputError(f"control ids {bad} are not among C01-C19")
    return out


def _sel(d, sample, policy=None, target=None):
    """Rows of one fish (and policy / target when the table has the column; '' in the column = every value)."""
    if d is None:
        return None
    m = np.ones(len(d), bool)
    for col, v in (("sample", sample), ("policy", policy), ("target", target)):
        if v is not None and col in d.columns:
            x = d[col].fillna("").astype(str)
            m &= ((x == str(v)) | (x == "")).to_numpy()
    return d[m]


BIND_KEYS = ("run_id", "panel_md5", "count_store_md5", "panel_version")


def _ledger_rows(ledger, sample, target, policy, carry, bind_columns=None, equivalence=None, path="stored ledger"):
    """{control_id: row dict} of the stored ledger for this call (MISSING rows are not a source).
    WL142 verify fixes (1) and (2): a carried row must name its fish (a ledger without a sample column, or a row with an
    empty sample, is refused: it would be carried for any fish), and its run / panel columns must equal the call's
    (`bind_columns`) unless `equivalence` = {column: reason} declares the stored run equivalent."""
    if ledger is None:
        return {}
    cand = ledger[ledger.control_id.isin(carry) & (ledger.status.astype(str) != "MISSING")] if "status" in ledger.columns else ledger
    if len(cand):
        if "sample" not in ledger.columns:
            raise GateInputError(f"{path}: no sample column: a carried control must name the fish it was run on (refused)")
        if (cand["sample"].fillna("").astype(str).str.strip() == "").any():
            raise GateInputError(f"{path}: a row to carry has an empty sample: a carried control must name the fish (refused)")
    g = ledger.copy()
    m = g["sample"].astype(str) == str(sample) if "sample" in g.columns else np.zeros(len(g), bool)
    g = g[m]
    g = _sel(g.drop(columns=["sample"]), None, policy, target)
    g = g[g.control_id.isin(carry) & (g.status != "MISSING")]
    eq = dict(equivalence or {})
    for k_ in BIND_KEYS:
        want = str((bind_columns or {}).get(k_) or "").strip()
        have = sorted(set(g[k_].fillna("").astype(str).str.strip())) if k_ in g.columns else []
        have = [h for h in have if h]
        if not have and not want:
            continue
        if want and have and have != [want] and k_ not in eq:
            raise GateInputError(f"{path}: carried rows have {k_} {have}, this call {want!r}: a ledger of another run / panel is refused "
                                 f"(declare an equivalence with --ledger-equivalence {k_}=<reason>)")
        if have and not want and k_ not in eq:
            raise GateInputError(f"{path}: carried rows are bound to {k_} {have} but this call gives none: give --{k_.replace('_', '-')} "
                                 f"or declare --ledger-equivalence {k_}=<reason>")
    dup = g.control_id[g.control_id.duplicated()]
    if len(dup):
        raise GateInputError(f"stored ledger: control {dup.iloc[0]} has more than one row for sample {sample!r} target {target!r}"
                             + (f" policy {policy!r}" if policy else "") + " (select with --policy, or one row per control)")
    return {r["control_id"]: r for r in g.to_dict("records")}


def _carry(led, cid, r, path):
    st = str(r.get("status", "")).strip()
    if st not in ("RUN", "NOT_TESTED"):
        raise GateInputError(f"stored ledger {path}: {cid} has status {st!r} (RUN, NOT_TESTED or MISSING)")
    if st == "NOT_TESTED":
        led.not_tested(cid, f"{r.get('reason', '')} (carried from {path})")
        return
    where = str(r.get("where", "")).strip()
    if not where:
        raise GateInputError(f"stored ledger {path}: {cid} is RUN without an evidence path (where): refused")
    res = str(r.get("result", "")).strip()
    if res not in ("PASS", "FAIL", "REPORTED"):
        raise GateInputError(f"stored ledger {path}: {cid} RUN with result {res!r} (PASS, FAIL or REPORTED)")
    if cid in gate.GATE_RULES and res == "REPORTED":
        raise GateInputError(f"stored ledger {path}: {cid} has a pass rule ({gate.GATE_RULES[cid]}) but its stored result is REPORTED")
    if led.real_fish and any(w in f"{where} {r.get('summary', '')}".lower() for w in gate._FIXTURE_WORDS):
        raise GateInputError(f"stored ledger {path}: {cid} is RUN with fixture evidence for a real fish ({where}); refused")
    n = str(r.get("n_cells", "") or "0").strip()
    n_cells = int(float(n)) if n not in ("", "nan") else 0
    cells = str(r.get("cells", ""))
    reason = ""
    if cid in gate.GATE_RULES:
        # WL142 verify fix (3): a carried control with a pass rule is re-evaluated from its own cells; a stored result that
        # disagrees with its cells is FAIL with the reason (never the stored PASS)
        parts = [c.strip() for c in cells.split("|") if c.strip()]
        verdicts = [c.rsplit(" ", 1)[-1] for c in parts]
        if not parts or any(v not in ("PASS", "FAIL") for v in verdicts):
            res, reason = "FAIL", f"carried {cid} has a pass rule but no per-cell verdicts in its cells column: cannot be re-evaluated"
        elif n_cells and n_cells != len(parts):
            res, reason = "FAIL", f"carried {cid}: n_cells {n_cells} but {len(parts)} cells listed"
        else:
            from_cells = "PASS" if all(v == "PASS" for v in verdicts) else "FAIL"
            if from_cells != res:
                reason = f"carried {cid}: stored result {res} disagrees with its cells ({from_cells}); re-evaluated from the cells"
                res = "FAIL"
    led.rows[cid] = dict(status="RUN", where=f"{path} | {where}", summary=f"{r.get('summary', '')} (carried from {path})".strip(),
                         reason=reason, result=res, n_cells=n_cells, cells=cells)


def gate_from_stored(sample, out_dir, targets=None, policy=None, ledger=None, carry=None, not_tested=None,
                     mapq_rows=None, kmer_rows=None, depth_rows=None, c12_pairs=None,
                     parity=None, parity_read_source="regions+unmapped",
                     spike_controls=None, spike_seed=20261207,
                     panel_dir=None, level=None, unit_level=None, holdout_level=None, holdout_fraction=None, holdout_reps=3,
                     holdout_seed=20261207, lineage_level=None,
                     filter_record=None, word_classes=None,
                     allow_not_tested=None, reference_binding=None, bind_columns=None, real_fish=True, log=print,
                     ledger_equivalence=None):
    """Gate table (one row per target x control) of one fish from stored inputs; writes the side tables and
    gate_C01_C19.tsv into out_dir. Arguments: see the module text and `nkmer_cli.py gate --help`. Paths or DataFrames.
    reference_binding = dict(panel_reference_sha256, approved_reference_sha256, assembly_version) (all three, or None:
    then every call fails with REFERENCE_NOT_BOUND). bind_columns = dict(run_id, count_store_md5, panel_md5,
    panel_version) written as columns (export --gate compares them with the run). Returns (table, side tables dict)."""
    os.makedirs(out_dir, exist_ok=True)
    say = log or (lambda *_a: None)
    out = lambda n: os.path.join(out_dir, n)  # noqa: E731
    ledger_path = ledger if isinstance(ledger, (str, os.PathLike)) else "stored ledger (table)"
    L = read_tsv(ledger, dtype=str, keep_default_na=False) if ledger is not None else None
    if L is not None and "control_id" not in L.columns:
        raise GateInputError(f"{ledger_path}: no control_id column (a gate table of gate.gate_table / fish_report)")
    carry = set(control_ids(carry) if carry else CIDS)
    declared = {}
    for k, v in (not_tested or {}).items():
        for c in control_ids(k):
            if not str(v).strip():
                raise GateInputError(f"--not-tested {c}: a reason is required")
            declared[c] = str(v)
    allow = {}
    for k, v in (allow_not_tested or {}).items():
        for c in control_ids(k):
            allow[c] = str(v)
    # ---- targets
    if targets:
        tg = list(targets)
    else:
        src = [d for d in (L, read_tsv(mapq_rows) if mapq_rows is not None else None, read_tsv(kmer_rows) if kmer_rows is not None else None)
               if d is not None and "target" in d.columns]
        tg = []
        for d in src:
            s = _sel(d, sample, policy)
            tg += [t for t in pd.unique(s.target.astype(str)) if t and t not in tg]
        if not tg:
            raise GateInputError("no target: give --target (repeatable) or a stored ledger / MAPQ / k-mer table with a target column")
    side, computed = {}, {}           # computed[cid] = {target: ('RUN', summary, where, cells) | NotTested}

    def every(cid, v):
        computed[cid] = {t: v for t in tg}

    # ---- C11
    if mapq_rows is not None:
        m = _sel(read_tsv(mapq_rows), sample, policy)
        if not len(m):
            every("C11", GC.NotTested(f"no MAPQ row for fish {sample} in the MAPQ table {{missing runtime dependency}}"))
        else:
            w = GC.mapq_side_by_side(m.drop(columns=[c for c in ("policy",) if c in m.columns]))
            w.to_csv(out("C11_MAPQ_side_by_side.tsv"), **KW)
            side["C11"] = w
            computed["C11"] = {}
            for t in tg:
                s = GC.mapq_status(w, targets=[t])
                computed["C11"][t] = s if isinstance(s, GC.NotTested) else ("RUN", s[1], out("C11_MAPQ_side_by_side.tsv"), None)
    # ---- C12
    if kmer_rows is not None or depth_rows is not None:
        if kmer_rows is None or depth_rows is None or not c12_pairs:
            raise GateInputError("C12 needs --kmer-rows, --depth-rows and at least one --c12-pair kmer_estimator:depth_estimator:mapq_column")
        K = _sel(read_tsv(kmer_rows), sample, policy)
        D = _sel(read_tsv(depth_rows), sample)
        pairs = []
        for p in c12_pairs:
            parts = str(p).split(":")
            if len(parts) != 3 or not all(parts):
                raise GateInputError(f"--c12-pair {p!r}: kmer_estimator:depth_estimator:mapq_column")
            pairs.append(tuple(parts))
        ok, why, longs, comps = {t: False for t in tg}, {}, [], []
        groups = K.groupby("control_set") if "control_set" in K.columns else [("", K)]
        for cs, ek in groups:
            lg, cp, w = GC.kmer_depth_one_table(ek, D, pairs)
            why.update(w)
            if len(cp):
                cp.insert(0, "control_set_kmer", cs)
                comps.append(cp)
                for t in pd.unique(cp.target):
                    if t not in w:
                        ok[t] = True
            if len(lg):
                longs.append(lg)
        if comps:
            pd.concat(comps, ignore_index=True).to_csv(out("C12_kmer_vs_depth_pairs.tsv"), **KW)
            side["C12"] = pd.concat(comps, ignore_index=True)
        if longs:
            pd.concat(longs, ignore_index=True).to_csv(out("C12_kmer_and_depth_one_table.tsv"), **KW)
        computed["C12"] = {t: ("RUN", "k-mer and depth rows of this target in one table; like units; ratio and difference per pair; "
                               + GC.C12_PAIR_MATCHING, out("C12_kmer_vs_depth_pairs.tsv"), None) if ok[t]
                           else GC.NotTested(why.get(t, "no depth estimate for this fish and target {missing runtime dependency}")) for t in tg}
    # ---- C13
    if parity is not None:
        P = _sel(read_tsv(parity), sample, policy)
        cells = GC.parity_cells(P, parity_read_source) if len(P) else []
        if cells:
            pd.DataFrame(cells).to_csv(out("C13_parity_cells.tsv"), **KW)
            every("C13", ("RUN", f"region-versus-full parity, read source {parity_read_source}", out("C13_parity_cells.tsv"), cells))
        else:
            every("C13", GC.NotTested(f"no parity row for fish {sample} at read source {parity_read_source} {{missing runtime dependency}}"))
    # ---- C14
    if spike_controls is not None:
        S = _sel(read_tsv(spike_controls), sample)
        need = {"control_set", "gc_count", "count"}
        if not need <= set(S.columns):
            raise GateInputError(f"--spike-controls needs the columns {sorted(need)} (+ optional group, sample)")
        cells, tabs, nt = [], [], None
        for cs, g in S.groupby("control_set", sort=True):
            c, tab = GC.composite_spike_cells(g.gc_count.to_numpy(), g["count"].to_numpy(float),
                                              g["group"].to_numpy() if "group" in g.columns else None, control_set=str(cs),
                                              sample=sample, policy=policy or "", seed=spike_seed)
            if isinstance(c, GC.NotTested):
                nt = c
            else:
                cells += c
                tabs.append(tab)
        if tabs:
            pd.concat(tabs, ignore_index=True).to_csv(out("C14_POS_composite_spikes.tsv"), **KW)
        if nt is not None or not cells:
            every("C14", nt or GC.NotTested(f"no control words for fish {sample} {{missing runtime dependency}}"))
        else:
            every("C14", ("RUN", "POS- composite spikes at known copy number from this fish's single-copy control-word counts",
                          out("C14_POS_composite_spikes.tsv"), cells))
    # ---- C15-C17
    if panel_dir is not None:
        if not level:
            raise GateInputError("--panel-dir needs --level (the level whose groups are rebuilt, e.g. family)")
        cat = GC.StoredCatalogue.from_dir(panel_dir, unit_level=unit_level)
        say(f"catalogue from {panel_dir}: {len(cat.markers):,} words, {len(cat.carriers)} carriers")
        jobs = [("C15", "leave-copy-out", lambda: GC.leave_copy_out_table(cat, level))]
        if holdout_level or holdout_fraction:
            kw = dict(holdout_level=holdout_level) if holdout_level else dict(fraction=float(holdout_fraction), reps=int(holdout_reps), seed=int(holdout_seed))
            jobs.append(("C16", "leave-group-out", lambda: GC.leave_group_out_table(cat, level, **kw)))
        if lineage_level:
            jobs.append(("C17", "leave-lineage-out", lambda: GC.leave_lineage_out_table(cat, level, lineage_level)))
        for cid, what, fn in jobs:
            tab = fn()
            p = out(f"{cid}_{what.replace('-', '_')}.tsv")
            tab.to_csv(p, **KW)
            side[cid] = tab
            s = GC.holdout_status(tab, what)
            every(cid, s if isinstance(s, GC.NotTested) else ("RUN", s[1] + " (reference side)", p, None))
    # ---- C18
    if filter_record is not None:
        R = read_tsv(filter_record)
        s = GC.check_filter_record(R, word_classes)
        where = filter_record if isinstance(filter_record, (str, os.PathLike)) else out("C18_filter_record.tsv")
        if not isinstance(filter_record, (str, os.PathLike)):
            R.to_csv(where, **KW)
        every("C18", s if isinstance(s, GC.NotTested) else ("RUN", s[1], str(where), None))
    # ---- ledgers and gate
    rows = []
    for t in tg:
        led = gate.ControlLedger(sample, t, real_fish=real_fish)
        if reference_binding:
            led.bind_reference(reference_binding.get("panel_reference_sha256"), reference_binding.get("approved_reference_sha256"),
                               reference_binding.get("assembly_version"))
        stored = _ledger_rows(L, sample, t, policy, carry, bind_columns, ledger_equivalence, ledger_path)
        src = {}
        for cid in CIDS:
            given = [n for n, ok in (("computed by the gate command", cid in computed), ("stored ledger", cid in stored),
                                     ("--not-tested", cid in declared)) if ok]
            if len(given) > 1:
                raise GateInputError(f"{cid} for {sample} / {t} is given twice ({' and '.join(given)}): one source per control "
                                     "(limit the carried controls with --carry, e.g. --carry C01-C10)")
            if cid in computed:
                v = computed[cid][t]
                if isinstance(v, GC.NotTested):
                    led.not_tested(cid, v.reason)
                else:
                    led.run(cid, v[2], v[1], cells=v[3])
                src[cid] = "computed by the gate command"
            elif cid in stored:
                _carry(led, cid, stored[cid], ledger_path)
                src[cid] = f"carried from {ledger_path}"
            elif cid in declared:
                led.not_tested(cid, declared[cid])
                src[cid] = "declared NOT_TESTED (--not-tested)"
            else:
                src[cid] = "no input (NOT_RUN)"
        tab, fails = gate.gate_table(led, allow_not_tested=allow)
        tab["run_state"] = np.where(tab.status == "RUN", RUN, NOT_RUN)
        tab["control_source"] = tab.control_id.map(src)
        tab["computed_by_this_command"] = tab.control_id.isin(COMPUTED_HERE)
        if policy:
            tab["policy"] = policy
        if reference_binding:
            tab["panel_reference_sha256"] = str(reference_binding.get("panel_reference_sha256", "")).lower()
        for k, v in (bind_columns or {}).items():
            if v:
                tab[k] = v
        rows.append(tab)
    G = pd.concat(rows, ignore_index=True)
    assert not ((G.run_state == NOT_RUN) & G.gate_state.isin(["PASS", "PASS_REPORTED"])).any(), "a control that did not run reads PASS"
    G.to_csv(out("gate_C01_C19.tsv"), **KW)
    return G, side
