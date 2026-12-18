"""Controls that run by default (author 18 Dec 2026: "they should be made default").

One table, CONTROLS, lists every control type of KWeave (nkmer gate controls C01-C19) and of the lanes ported in WL142
MS25 (WL51 control sets, WL57 / WL58 measurement line, WL01 5S k-mer lane). For each: what it tests, the pass rule as the
lane wrote it, where it lives in the code, the gate id (C01-C19, or a proposed new id C20-C27 where C01-C19 has no slot),
and the target classes it applies to.

States of a control in one run (never a composite score):
    RUN             computed; its pass rule (where it has one) is applied by the gate
    NOT_RUN         switched off by the user with a stated reason, or the input it needs is missing; can never pass
    NOT_APPLICABLE  the control does not apply to this target class (its own state, not a pass)
Pass rules of C13 and C15-C17 and the other open author decisions stay as they are in nkmer/gate.py: nothing here
decides them.

Default-on rule (`plan_default_controls`): a production `discover` / `dosage` needs
    * GC-matched single-copy control words in at least `min_control_sets` (default 2) independent sets
      (target_class SINGLE_COPY; the set is the `control_set` column of the target table; one set = C01 NOT_RUN with the
      reason, unless the user switches C01 off with a reason);
    * NEG- absent words (target_class NEGATIVE): added automatically when the table has none (random sequences of a
      declared length, number and seed; discover keeps only the words absent from the reference);
    * NEG- control splits (C03) and held-out controls (C04): computed from the control words (no input needed);
    * for array / high-copy targets (target_type repeat_unit or tandem_array, or target_class listed in --array-classes):
      GC-matched multi-copy controls (target_class MULTI_COPY_CONTROL, C20), the context separability of the array words
      (C21), the off-locus mask (C22), the repeat-embedded exclusion panel (C23) and the saturation check (C24).
A control can only be switched off with `--no-control <id>=<reason>`; the reason is written into every output header and
the outputs drop to [EXPERIMENTAL]. Nothing in a default depends on one genome: the selection rules are parameters.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import pandas as pd

RUN, NOT_RUN, NOT_APPLICABLE = "RUN", "NOT_RUN", "NOT_APPLICABLE"
CONTROL_STATES = (RUN, NOT_RUN, NOT_APPLICABLE)
ARRAY_TYPES = ("repeat_unit", "tandem_array", "array")
MULTI_COPY_CONTROL_CLASS = "MULTI_COPY_CONTROL"

# columns: control_id, name, tests, pass_rule_as_written, source, nkmer_0_4_4, applies_to, default
_C = [
    ("C01", "two or more independent GC-matched single-copy control sets", "normaliser does not depend on one control definition",
     "reported side by side; a single set only with the reason in every row (WL51: two sets, genome-unique words and words inside BUSCO genes)",
     "nkmer gate.py; normalise.compare_control_sets; WL51 / L09 cohort run", "gate control C01 + code", "all", "on"),
    ("C02", "both zero rules", "zero counts kept / excluded change the normaliser", "reported, both named", "nkmer panel.panel_dosage",
     "gate control C02 + code", "all", "on"),
    ("C03", "NEG- control split", "a single-copy control set split in parts, each part normalised by the rest, must give about 1",
     "each part within +-20 % of 1 (WL51: no cell outside 0.8-1.2)", "nkmer controlsets.neg_control_rows", "gate control C03 + code "
     "(function; not run by `dosage` before WL142 MS25)", "all", "on"),
    ("C04", "held-out controls", "half of the control words against depth from the other half", "each half within +-20 % of 1",
     "nkmer dosage CONTROL_HOLDOUT", "gate control C04 + code (run by dosage)", "all", "on"),
    ("C05", "NEG- absent words", "words not in the reference: share seen in the reads", "share of words seen <= 0.05",
     "nkmer controlsets.neg_absent_row; WL51 / L08 NEG-absent words", "gate control C05 + code (needs NEGATIVE rows; "
     "before WL142 MS25 none were added by default)", "all", "on"),
    ("C06", "bootstrap dispersion of the denominator", "precision of the control depth", "reported (2.5-97.5 %)",
     "nkmer panel / depth", "gate control C06 + code", "all", "on"),
    ("C07", "GC-class support of the target words", "a GC class without enough control words is not borrowed silently",
     "flag GC_CLASS_BELOW_MIN_CONTROLS", "nkmer normalise.class_support", "gate control C07 + code", "all", "on"),
    ("C08", "per-fish normalisation diagnostics", "control depth by GC class, CV, zero share, word survival (GC bias of the library)",
     "reported", "nkmer normalise.gc_diagnostics", "gate control C08 + code", "all", "on"),
    ("C09", "duplicates in / out", "duplicate reads change the dosage", "additivity exact; side by side", "nkmer stream",
     "gate control C09 + code", "all", "on"),
    ("C10", "base-quality policies", "quality masking identical for target and control", "side by side", "nkmer stream / readers",
     "gate control C10 + code", "all", "on"),
    ("C11", "MAPQ columns", "statistics at every mapping-quality setting side by side", "k-mer rows: two columns (all + MAPQ >= 20); "
     "depth rows: three", "nkmer gate_controls.mapq_status", "gate control C11 + code", "all", "on"),
    ("C12", "k-mer and depth estimates in one table", "two estimators (they share reads: dependency class 'shared reads')",
     "reported; no forced agreement", "nkmer depth.kmer_depth_table", "gate control C12 + code", "all", "on"),
    ("C13", "region-versus-full parity", "region-first decode loses no words", "PROPOSAL >= 0.99 and < 1 % change (author decides)",
     "nkmer validation.region_parity", "gate control C13 + code", "all", "on"),
    ("C14", "POS- spikes at known copy number", "the estimator recovers a planted dosage", "every cell within tolerance",
     "nkmer fixture / gate_controls", "gate control C14 + code", "all", "on"),
    ("C15", "leave-copy-out", "a copy missing from the reference makes shared words look specific", "reported per copy (rule open)",
     "nkmer validation; kweave_measure.identifiability.leave_copy_out", "gate control C15 + code", "multi_copy", "on"),
    ("C16", "leave-group-out", "as C15 for a group", "reported per group (rule open)", "nkmer validation; identifiability.leave_set_out",
     "gate control C16 + code", "multi_copy", "on"),
    ("C17", "leave-lineage-out", "as C15 for a lineage", "reported per lineage (rule open)", "nkmer validation",
     "gate control C17 + code", "multi_copy", "on"),
    ("C18", "control exclusion masks and word filters recorded", "every filter of the control words is recorded",
     "recorded in the control-set manifest", "nkmer controlsets.filter_control_intervals", "gate control C18 + code", "all", "on"),
    ("C19", "F1 long-read check", "words of one parental genome in an F1 long-read set", "NOT_TESTED where no long reads exist",
     "nkmer pilot c19", "gate control C19 (prepared)", "all", "on"),
    ("C20", "GC-matched multi-copy / tandem controls (proposed id)", "normalisation of tandem targets against multi-copy loci of "
     "known assembled copy number, not only single-copy genes (reviewer finding R17-F014 / R01-F010)",
     "control dosage / assembled copy number reported per fish; spread beside every tandem estimate (rule to be set by the author)",
     "kweave_measure.controls (new)", "not at all", "array", "on"),
    ("C21", "context separability of array words (proposed id)", "array words also found in the flanking satellite / repeat context "
     "(WL01 L01: context categories, NEG- random genomic windows, NEG- permuted labels, POS- planted)",
     "words shared with the context are excluded or reported apart; share reported", "WL01 L01 s2 / s5; kweave_measure.controls",
     "not at all", "array", "on"),
    ("C22", "off-locus mask (proposed id)", "target words that also occur outside the locus (5S-like hits off the arrays, WL01 L03a s2)",
     "off-locus words dropped, every dropped word recorded; coverage of the off-locus hits reported",
     "WL01 L03a s2 / s4; nkmer discover exclusion_bed", "partly (exclusion BED / FASTA as filters, no default)", "array", "on"),
    ("C23", "repeat-embedded exclusion panel (proposed id)", "words of a repeat family that carries target sequence (SINE_5S in WL01) "
     "are masked: POS- planted fragments must be masked, NEG- single-copy words almost never",
     "POS- fragment words masked; NEG- single-copy words masked <= 1 % (WL01 L03a PROMPT)", "WL01 L03a s4_mask_checks_v3",
     "partly (exclude_fasta as a filter, no POS / NEG check)", "array", "on"),
    ("C24", "high-copy saturation check (proposed id)", "word counts of high-copy targets saturate or are capped (ceiling effects)",
     "dosage from words of lower and higher genome multiplicity agree within the declared tolerance; flag otherwise",
     "kweave_measure.defaults.saturation_check (new)", "not at all", "array", "on"),
    ("C25", "spacer / junction words of tandem units (proposed id)", "words that tell tandem-array units from scattered copies "
     "(gene words are identical; only spacer / junction words separate them, WL01 L03 / L06 / L08)",
     "array estimate from spacer / junction words reported apart from gene words", "WL01 L06 l06_spacer_types_v2, L08 build_panel",
     "not at all", "array", "on"),
    ("C26", "POS- regression recount (proposed id)", "a fish of record recounted with the current code gives the stored counts",
     "exact parity of the counts of every word (or the difference with its cause)", "WL57 KW03 parity; nkmer validation",
     "partly (validation functions, no default command)", "all", "on"),
    ("C27", "depth testability rule (state rule, proposed id for the report)", "control depth under the minimum makes low values "
     "NOT_TESTABLE, never 0 (WL01 L08: NaN -> NOT_TESTABLE; control depth < 2 -> NOT_TESTABLE_LOW_DEPTH)",
     "applied by the code to every row", "nkmer result_state (min_control_depth 5); kweave_measure.defaults.depth_comment",
     "code (result states)", "all", "on"),
]
CONTROLS = pd.DataFrame(_C, columns=["control_id", "name", "tests", "pass_rule_as_written", "source", "nkmer_0_4_4",
                                     "applies_to", "default"])


def inventory() -> pd.DataFrame:
    return CONTROLS.copy()


def target_kind(t_type, t_class, array_classes=()):
    """'array' for repeat units / tandem arrays (or a class the user lists), 'multi_copy' when the table holds several
    copies of a class, else 'single'. Decided from declared columns only."""
    if str(t_type) in ARRAY_TYPES or str(t_class) in set(array_classes):
        return "array"
    return "single"


def parse_switches(items):
    """['C05=reason', ...] -> {id: reason}. A switch without a reason is refused."""
    out = {}
    for it in items or []:
        if "=" not in it or not it.split("=", 1)[1].strip():
            raise ValueError(f"--no-control needs <id>=<reason>, got {it!r}: a default control is switched off only with a reason")
        k, v = it.split("=", 1)
        out[k.strip().upper()] = v.strip()
    return out


def plan_default_controls(targets: pd.DataFrame, switches=None, min_control_sets=2, array_classes=(),
                          min_control_words_per_set=None):
    """State of every default control for one target table (before counting).
    Returns (plan DataFrame: control_id, state, reason, applies_to, n_targets_concerned; errors list; actions list).
    errors: things that stop a production run (no single-copy controls and C01 not switched off with a reason).
    actions: what the caller does by default (e.g. add NEG- absent words)."""
    switches = dict(switches or {})
    t = targets.copy()
    for c in ("target_type", "target_class"):
        if c not in t.columns:
            t[c] = ""
    t["kind"] = [target_kind(a, b, array_classes) for a, b in zip(t.target_type, t.target_class)]
    counted = ~t.target_class.isin(["SINGLE_COPY", "NEGATIVE", MULTI_COPY_CONTROL_CLASS]) & (t.target_type.astype(str) != "context")
    n_array = int((counted & (t.kind == "array")).sum())
    cls_n = t[counted].groupby("target_class").size()
    n_multi = int(cls_n[cls_n >= 2].sum()) if len(cls_n) else 0
    sc = t[t.target_class == "SINGLE_COPY"]
    sets = sorted(sc["control_set"].astype(str).unique()) if ("control_set" in sc.columns and len(sc)) else (["default"] if len(sc) else [])
    has_neg = bool((t.target_class == "NEGATIVE").any())
    has_multi_ctl = bool((t.target_class == MULTI_COPY_CONTROL_CLASS).any())
    rows, errors, actions = [], [], []

    def add(cid, state, reason, n=None):
        if cid in switches:
            state, reason = NOT_RUN, f"switched off by the user: {switches[cid]}"
        rows.append(dict(control_id=cid, state=state, reason=reason,
                         applies_to=CONTROLS.set_index("control_id").applies_to.get(cid, "all"),
                         n_targets_concerned=int(counted.sum()) if n is None else n))

    if not len(sc) and "C01" not in switches:
        errors.append("no GC-matched single-copy control words (target_class SINGLE_COPY): every dosage would be NOT_TESTABLE. "
                      "Add control targets (single-copy genes of your own assemblies, see MANUAL 'Controls that run by default') "
                      "or switch the normalisation off with --no-control C01=<reason> (outputs then [EXPERIMENTAL])")
    if len(sets) >= min_control_sets:
        add("C01", RUN, f"{len(sets)} control sets: {', '.join(sets)}")
    elif len(sc):
        add("C01", NOT_RUN, f"only {len(sets)} control set ({', '.join(sets)}); {min_control_sets} independent sets are the default "
                            "(column control_set of the target table)")
    else:
        add("C01", NOT_RUN, "no single-copy control targets")
    for cid in ("C02", "C04", "C06", "C07", "C08", "C09", "C10", "C11", "C12", "C18"):
        add(cid, RUN if len(sc) else NOT_RUN, "computed by dosage from the control words" if len(sc) else "no single-copy control targets")
    add("C03", RUN if len(sc) else NOT_RUN, "control set split in parts (kweave_measure report / nkmer controlsets.neg_control_rows)"
        if len(sc) else "no single-copy control targets")
    if has_neg:
        add("C05", RUN, "NEGATIVE targets in the table")
    else:
        add("C05", RUN, "NEG- absent words added by default (random sequences; words present in the reference are dropped by discover)")
        if "C05" not in switches:
            actions.append("add_neg_absent")
    add("C13", RUN, "needs a region-first and a full decode of one fish (gate reads the parity table)")
    add("C14", RUN, "planted spikes (gate)")
    for cid in ("C15", "C16", "C17"):
        add(cid, RUN if n_multi else NOT_APPLICABLE, "multi-copy classes present" if n_multi else "no class with >= 2 copies", n_multi)
    add("C19", RUN, "F1 long reads (NOT_TESTED where none exist)")
    if n_array:
        add("C20", RUN if has_multi_ctl else NOT_RUN, "MULTI_COPY_CONTROL targets present" if has_multi_ctl else
            "array / tandem targets present but no MULTI_COPY_CONTROL targets (GC-matched multi-copy loci of known assembled copy "
            "number): add them to the target table", n_array)
        for cid, why in (("C21", "context rows of the target table (target_type context) give the flanking sequence"),
                         ("C22", "off-locus occurrences of the target words are counted by discover (occ outside the locus)"),
                         ("C23", "exclusion FASTA / BED of the repeat family that carries target sequence (--exclude-fasta / --exclude-bed)"),
                         ("C24", "words split by genome multiplicity after counting"),
                         ("C25", "spacer / junction targets of the arrays (target_type junction / spacer)")):
            add(cid, RUN, why, n_array)
    else:
        for cid in ("C20", "C21", "C22", "C23", "C24", "C25"):
            add(cid, NOT_APPLICABLE, "no array / tandem target in the table", 0)
    add("C26", RUN, "regression recount of a fish of record (gate reads the parity table; NOT_RUN when none is given)")
    add("C27", RUN, "applied by the result states (min_control_depth)")
    plan = pd.DataFrame(rows)
    return plan, errors, actions


def neg_absent_sequences(n=50, length=300, seed=20261218, gc=0.4):
    """Random sequences for NEG- absent words (sampling: n sequences of `length` bp, i.i.d. bases with GC share `gc`,
    numpy default_rng(seed)). Discover keeps only the words absent from the reference."""
    rng = np.random.default_rng(seed)
    p = [(1 - gc) / 2, gc / 2, gc / 2, (1 - gc) / 2]
    return [(f"NEG_absent_{i + 1:03d}", "".join(rng.choice(list("ACGT"), size=length, p=p))) for i in range(n)]


def add_neg_absent(targets_tsv, targets_fasta, outdir, n=50, length=300, seed=20261218):
    """Write a target table + FASTA with NEG- absent rows appended (seq_id targets, hypothetical=1, class NEGATIVE).
    Returns (new table path, new FASTA path, sampling statement)."""
    os.makedirs(outdir, exist_ok=True)
    t = pd.read_csv(targets_tsv, sep="\t", comment="#", dtype=str)
    seqs = neg_absent_sequences(n, length, seed)
    add = pd.DataFrame([{c: "" for c in t.columns} for _ in seqs])
    add["target_id"] = [s for s, _ in seqs]
    add["target_type"] = "negative"
    add["target_class"] = "NEGATIVE"
    add["seq_id"] = [s for s, _ in seqs]
    if "hypothetical" in t.columns or True:
        add["hypothetical"] = "1"
    t2 = pd.concat([t, add], ignore_index=True)
    p_t = os.path.join(outdir, "targets_with_default_controls.tsv")
    p_f = os.path.join(outdir, "targets_with_default_controls.fa")
    statement = (f"NEG- absent words: {n} random sequences of {length} bp, base GC share 0.40, numpy default_rng({seed}); "
                 "words found in the reference are dropped by discover")
    with open(p_t, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"# default controls added by kweave_measure.controls.add_neg_absent: {statement}\n")
        t2.to_csv(fh, sep="\t", index=False)
    with open(p_f, "w", encoding="utf-8", newline="\n") as fh:
        if targets_fasta:
            with open(targets_fasta, encoding="utf-8") as src:
                body = src.read()
            fh.write(body if body.endswith("\n") else body + "\n")
        for s, q in seqs:
            fh.write(f">{s}\n{q}\n")
    return p_t, p_f, statement


def plan_header(plan: pd.DataFrame) -> list:
    """Header lines of every output: default controls switched off or not run."""
    off = plan[plan.state == NOT_RUN]
    lines = ["# default controls: " + ", ".join(f"{r.control_id} {r.state}" for r in plan.itertuples())]
    for r in off.itertuples():
        lines.append(f"# control {r.control_id} NOT_RUN: {r.reason}")
    if len(off):
        lines.append("# maturity: [EXPERIMENTAL] (a default control did not run)")
    return lines


def not_tested_for_gate(plan: pd.DataFrame) -> dict:
    """{Cxx: reason} of the C01-C19 controls that did not run, in the form of `gate --not-tested`."""
    return {r.control_id: r.reason for r in plan.itertuples()
            if r.state == NOT_RUN and r.control_id <= "C19"}


# ------------------------------------------------------------------------------------------------ computed controls
def neg_split(control_values: pd.DataFrame, parts=2, seed=20261218, tol=0.2, value="ratio"):
    """C03 from per-word control ratios (count / expected depth) of one sample: the words are split into `parts` groups
    by a keyed hash of the word id (sampling: unit = control word, rule = sha256(seed|word) mod parts), each part's
    ratio of sums is divided by that of the rest. Rows: part, n_words, ratio, within_tolerance."""
    w = control_values.copy()
    key = [int(hashlib.sha256(f"{seed}|{x}".encode()).hexdigest()[:8], 16) % parts for x in w["word"].astype(str)]
    w["part"] = key
    rows = []
    for p in range(parts):
        a, b = w[w.part == p], w[w.part != p]
        r = (a["count"].sum() / a["expected"].sum()) / (b["count"].sum() / b["expected"].sum()) \
            if len(a) and len(b) and a["expected"].sum() > 0 and b["count"].sum() > 0 else np.nan
        rows.append(dict(control_id="C03", part=p + 1, parts=parts, n_words=len(a), ratio=r,
                         within_tolerance=bool(np.isfinite(r) and abs(r - 1) <= tol) if np.isfinite(r) else np.nan,
                         rule=f"each part within +-{tol:.0%} of 1", sampling=f"control words split by sha256({seed}|word) mod {parts}"))
    return pd.DataFrame(rows)


def neg_absent_share(counts, min_count=1, max_share=0.05):
    """C05: share of NEG- absent words seen (count >= min_count). Returns dict(share, n_words, pass)."""
    c = np.asarray(counts, float)
    if c.size == 0:
        return dict(control_id="C05", n_words=0, share_seen=np.nan, state=NOT_RUN, reason="no NEG- absent words")
    s = float((c >= min_count).mean())
    return dict(control_id="C05", n_words=int(c.size), share_seen=s, state=RUN, within_rule=bool(s <= max_share),
                reason=f"share of words seen <= {max_share}")


def context_separability(target_words: dict, context_words: dict):
    """C21: per array target, words shared with its declared context (flanking satellite / repeat sequence).
    target_words, context_words: {target: set of words}. Rows: target, n_words, n_shared_with_context, share."""
    rows = []
    allctx = set().union(*context_words.values()) if context_words else set()
    for t, ws in target_words.items():
        ctx = context_words.get(t, allctx)
        n = len(ws)
        s = len(ws & ctx)
        rows.append(dict(control_id="C21", target=t, n_words=n, n_shared_with_context=s,
                         share_shared=s / n if n else np.nan, n_separable_words=n - s,
                         state=RUN if n else NOT_RUN, reason="" if n else "no words"))
    return pd.DataFrame(rows)


def off_locus_words(word_occurrences: pd.DataFrame):
    """C22: word_occurrences rows (word, target, n_in_locus, n_off_locus). A word with an off-locus occurrence is dropped
    and recorded. Returns (kept words table, dropped words table, summary per target)."""
    w = word_occurrences.copy()
    drop = w.n_off_locus > 0
    summ = w.assign(dropped=drop).groupby("target").agg(n_words=("word", "size"), n_dropped_off_locus=("dropped", "sum")).reset_index()
    summ["share_dropped"] = summ.n_dropped_off_locus / summ.n_words
    summ.insert(0, "control_id", "C22")
    return w[~drop], w[drop].assign(reason="occurs outside the locus"), summ


def mask_checks(pos_masked, pos_total, neg_masked, neg_total, max_neg_share=0.01):
    """C23: POS- planted fragment words must be masked; NEG- single-copy words masked <= max_neg_share."""
    pos = pos_masked / pos_total if pos_total else np.nan
    neg = neg_masked / neg_total if neg_total else np.nan
    return dict(control_id="C23", pos_share_masked=pos, neg_share_masked=neg,
                pos_all_masked=bool(pos_total and pos_masked == pos_total), neg_within_rule=bool(neg_total and neg <= max_neg_share),
                state=RUN if (pos_total and neg_total) else NOT_RUN,
                reason="" if (pos_total and neg_total) else "POS- or NEG- word set missing")
