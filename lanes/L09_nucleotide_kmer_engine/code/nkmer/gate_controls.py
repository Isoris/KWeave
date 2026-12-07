"""Controls C11-C19 of the gate, computed from STORED per-fish counts and reference-side tables (lane WL70, 2026-12-07).

Every function here gives CELL VALUES or a table; the verdict stays with gate.ControlLedger (GATE_RULES, per cell).
No function reads a CRAM / BAM / FASTQ. A control whose input is missing returns a NotTested with the cause in
braces ({missing runtime dependency}, {definition}); it is never turned into a pass.

C11  mapq_side_by_side      the MAPQ columns (0 included / 0 excluded / >= 20) of one estimate, side by side. Default rule
                            since 8 Dec 2026 (author decision WL70-Q2-C11-third-column: "accept the two columns for C11"):
                            for k-mer rows C11 is RUN with the two columns MAPQ0_included + MAPQ20_or_more; the
                            MAPQ0_excluded (MAPQ >= 1) column is reported when it exists and is not required. Rows of any
                            other method (depth) still need all three columns. mapq_status(required=MAPQ_COLUMNS) gives the
                            three-column rule of 7 Dec for every method.
C12  kmer_depth_one_table   depth.kmer_depth_table on k-mer rows and depth rows of the same fish; unlike units refused
C13  parity_cells           cells of the parity rule from a validation.region_parity table (region store against full decode)
C14  composite_spike_cells  POS- spikes at known copy number built from the fish's OWN stored counts: each spike word = sum of the
                            counts of c held-out single-copy control words of one GC class (the count a word present c
                            times would get), estimated by panel.panel_dosage against the remaining control words
C15  leave_copy_out_table   validation.leave_copy_out on a catalogue rebuilt from its stored tables (copies = carriers)
C16  leave_group_out_table  validation.leave_group_out (sets = values of a level, or a random share of the copies)
C17  leave_lineage_out_table validation.leave_lineage_out
C18  filter_record / check_filter_record   the recorded filters of every word set, recounted from the word table
C19  (no function: needs a long-read pass; see pilot/c19_f1_longread_pass.py, gated)
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import validation
from .fixture import DOSAGE_REL_TOL
from .depth import kmer_depth_table, UnitMismatchError
from .panel import panel_dosage

MAPQ_COLUMNS = ("MAPQ0_included", "MAPQ0_excluded", "MAPQ20_or_more")
MAPQ_COLUMNS_REQUIRED_KMER = ("MAPQ0_included", "MAPQ20_or_more")   # author decision WL70-Q2-C11-third-column, 8 Dec 2026
KMER_METHOD_PATTERN = "k-mer"                                       # `method` values that are k-mer rows (e.g. 'K2-type k-mer')
C11_DECISION = "WL70-Q2-C11-third-column (author, 8 Dec 2026: two columns accepted for k-mer rows; MAPQ >= 1 column not required)"
SPIKE_REL_TOL = DOSAGE_REL_TOL  # the stated tolerance of the POS- spike tests (imported, never a second constant)
SPIKE_SENSITIVITY = ("C14 composite spike: checks the ratio-of-sums arithmetic of the estimator on this fish's counts. Mutation test "
                     "(verify\\c14_mutation_test.py): it detects an estimator bias of 14-16 % or more, saturation and additive offsets; it does "
                     "NOT detect a bias of 10 % or less, GC-model errors (spike GC is drawn from the control GC distribution), a circular "
                     "denominator, or anything upstream of the counts (multi-copy mapping, collapsed loci, MAPQ loss). A small pool (BUSCO set: "
                     "about 4,057 words) is resampled with replacement, so the spread between replicates is smaller than with independent words.")
C12_PAIR_MATCHING = ("pairs are matched on the MAPQ column only; duplicates and base quality of the depth row are those of its read_source "
                     "(U1b: duplicates excluded, no base-quality mask; W25: duplicates included, no base-quality mask), whatever the k-mer policy")
COVERAGE_ONLY_NOTE = ("single-family catalogue: at level 'family' there is no competing group, so assigned_to / correct / false rates are trivial; "
                      "this table measures COVERAGE (does a panel built without the copy / set still carry its words), not specificity")
SPIKE_COPY_NUMBERS = (1, 2, 5, 10, 50, 150, 900)


@dataclass
class NotTested:
    """A control that could not be computed: reason carries the cause in braces."""
    reason: str


def md5_file(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ C11
def mapq_side_by_side(rows: pd.DataFrame, by=("sample", "target", "method", "estimator", "control_set", "min_base_quality", "duplicates"),
                      column="mapq_column", value="estimate"):
    """rows: long table, one row per estimate and MAPQ column (column values among MAPQ_COLUMNS). Returns the wide
    table: one row per `by`, one column per MAPQ column (NaN where the column was not computed), n_columns_present,
    columns_missing, ratio_ge20_over_all. Nothing is filled in or derived."""
    bad = sorted(set(rows[column]) - set(MAPQ_COLUMNS))
    if bad:
        raise ValueError(f"unknown MAPQ column label(s) {bad}; allowed: {MAPQ_COLUMNS}")
    by = [b for b in by if b in rows.columns]
    dup = rows.duplicated(by + [column])
    if dup.any():
        raise ValueError(f"{int(dup.sum())} duplicate rows for one MAPQ column: the side-by-side table needs one value per cell")
    w = rows.pivot(index=by, columns=column, values=value).reindex(columns=list(MAPQ_COLUMNS)).reset_index()
    present = w[list(MAPQ_COLUMNS)].notna()
    w["n_columns_present"] = present.sum(axis=1).to_numpy()
    w["columns_missing"] = ["|".join(c for c in MAPQ_COLUMNS if not present.loc[i, c]) for i in present.index]
    w["ratio_ge20_over_all"] = w["MAPQ20_or_more"] / w["MAPQ0_included"]
    w.columns.name = None
    return w


def mapq_status(wide: pd.DataFrame, target_col="target", targets=None, required=None, method_col="method"):
    """('RUN', summary) when, for EVERY target asked, at least one method row holds its required MAPQ columns; else
    NotTested naming the missing column(s). Required columns (default rule, decision WL70-Q2-C11-third-column): a k-mer
    row (method contains 'k-mer') needs MAPQ0_included + MAPQ20_or_more; a row of any other method, or a table without
    a method column, needs all three. required=<tuple of columns> sets one requirement for every row (MAPQ_COLUMNS = the
    three-column rule). targets=None: every target of the table."""
    tg = list(targets) if targets is not None else list(pd.unique(wide[target_col]))
    if not tg:
        return NotTested("no MAPQ side-by-side row for this call {missing runtime dependency}")
    is_kmer = (wide[method_col].astype(str).str.contains(KMER_METHOD_PATTERN, case=False, regex=False).to_numpy()
               if method_col in wide.columns else np.zeros(len(wide), bool))
    if required is not None:
        bad = sorted(set(required) - set(MAPQ_COLUMNS))
        if bad:
            raise ValueError(f"unknown MAPQ column label(s) {bad}; allowed: {MAPQ_COLUMNS}")
    have = wide[list(MAPQ_COLUMNS)].notna()
    ok_row = np.array([all(have.iloc[i][c] for c in (required if required is not None else
                                                     (MAPQ_COLUMNS_REQUIRED_KMER if is_kmer[i] else MAPQ_COLUMNS)))
                       for i in range(len(wide))], bool)
    miss, n_two = {}, 0
    for t in tg:
        sel = (wide[target_col] == t).to_numpy()
        if not (sel & ok_row).any():
            s = wide[sel]
            got = sorted({c for c in MAPQ_COLUMNS if len(s) and s[c].notna().any()})
            need = required if required is not None else (MAPQ_COLUMNS_REQUIRED_KMER if (sel & is_kmer).any() else MAPQ_COLUMNS)
            miss[t] = [c for c in need if c not in got] or [c for c in MAPQ_COLUMNS if c not in got] or ["(no single row holds the required columns)"]
        elif not (sel & ok_row & have.MAPQ0_excluded.to_numpy()).any():
            n_two += 1
    if miss:
        cols = sorted({c for v in miss.values() for c in v})
        return NotTested(f"MAPQ column(s) {', '.join(cols)} not computed for {len(miss)} of {len(tg)} target(s) "
                         f"({'; '.join(sorted(miss))[:200]}): the stored groups split records at MAPQ 20 only "
                         "(lo = MAPQ < 20 + unmapped + 255), so MAPQ 1-19 cannot be separated from MAPQ 0 "
                         "{missing runtime dependency: MAPQ interval store or depth pass}")
    if n_two:
        return "RUN", (f"MAPQ columns side by side for {len(tg)} target(s); {n_two} with the two columns MAPQ0_included + MAPQ20_or_more "
                       f"of k-mer rows (MAPQ0_excluded not computed; not required: decision {C11_DECISION})")
    return "RUN", f"three MAPQ columns present for {len(tg)} target(s)"


# ------------------------------------------------------------------------------------------------ C12
def kmer_depth_one_table(kmer_rows: pd.DataFrame, depth_rows: pd.DataFrame, pairs):
    """One table per fish and target with both method types (depth.kmer_depth_table). Unlike units are REFUSED by the
    engine (UnitMismatchError); here the refusal is caught per target and returned as a reason, never forced.
    A pair whose depth estimate is 0 has no ratio: k-mer 0 / depth 0 (NaN) is flagged DEPTH_ZERO_KMER_ZERO_NO_RATIO and is
    NOT a run of the control for that target; k-mer > 0 / depth 0 (infinite) is flagged DEPTH_ZERO_RATIO_INFINITE and
    stays reported. Pairs are matched on the MAPQ column only (column pair_matching).
    Returns (long table, comparison table, {target: reason}) - targets with no depth row or with no pair that has a
    ratio are named in the dict (their flagged rows stay in the comparison table)."""
    reasons = {}
    k_t, d_t = set(kmer_rows.target), set(depth_rows.target) if len(depth_rows) else set()
    for t in sorted(k_t - d_t):
        reasons[t] = "no depth estimate for this fish and target {missing runtime dependency}"
    longs, comps = [], []
    for t in sorted(k_t & d_t):
        try:
            lg, cp = kmer_depth_table(kmer_rows[kmer_rows.target == t], depth_rows[depth_rows.target == t], pairs)
        except UnitMismatchError as e:
            reasons[t] = f"units differ between the k-mer and the depth row: {e} {{definition}}"
            continue
        if not len(cp):
            reasons[t] = "no (k-mer, depth) pair declared comparable for this target {definition}"
            continue
        r = cp.ratio_kmer_over_depth.to_numpy(float)
        cp["pair_flag"] = np.where(np.isnan(r), "DEPTH_ZERO_KMER_ZERO_NO_RATIO", np.where(np.isinf(r), "DEPTH_ZERO_RATIO_INFINITE", ""))
        cp["pair_matching"] = C12_PAIR_MATCHING
        longs.append(lg)
        comps.append(cp)
        if np.isnan(r).all():
            reasons[t] = ("the depth estimate is 0 and the k-mer estimate is 0 in every pair: no ratio can be formed "
                          "{missing runtime dependency: depth 0}")
    return (pd.concat(longs, ignore_index=True) if longs else pd.DataFrame(),
            pd.concat(comps, ignore_index=True) if comps else pd.DataFrame(), reasons)


# ------------------------------------------------------------------------------------------------ C13
def parity_cells(parity: pd.DataFrame, read_source="regions+unmapped"):
    """Cells of the gate's parity rule from a validation.region_parity table (one fish, one policy).
    word_class row: recovered = share_recovered, change = relative_change; a class with any word GAIN gets recovered
    NaN (a region stream is a subset of the full stream: a gain is an error and never passes).
    estimate row: recovered = region value / full value, change = relative_change."""
    p = parity[parity.read_source == read_source]
    cells = []
    for r in p.itertuples():
        if r.row_type == "word_class":
            rec = float(r.share_recovered) if not (float(r.n_words_with_gain) > 0) else np.nan
            cells.append(dict(cell=f"{read_source}|word_class|{r.name}", recovered=rec, change=float(r.relative_change)))
        else:
            full, reg = float(r.full_decode), float(r.region_mode)
            cells.append(dict(cell=f"{read_source}|estimate|{r.name}", recovered=(reg / full) if full else np.nan,
                              change=float(r.relative_change) if pd.notna(r.relative_change) else np.nan))
    return cells


# ------------------------------------------------------------------------------------------------ C14
def composite_spike_cells(gc, counts, groups=None, copy_numbers=SPIKE_COPY_NUMBERS, n_words=500, n_rep=20, pool_share=0.20,
                          rel_tol=SPIKE_REL_TOL, seed=20261207, gc_model="class_trimmed_mean", gc_model_kw=None, k=31,
                          control_set="", sample="", policy="", min_pool_per_class=20):
    """POS- spikes at known copy number from one fish's own control-word counts.

    Sampling (stated): unit = control word; the pool = a share `pool_share` of the control words drawn without
    replacement by numpy default_rng(seed) (whole groups when `groups` is given, e.g. the gene of each word); the
    denominator = all other control words. One spike word of copy number c = the sum of the counts of c pool words
    of ONE GC count (drawn with replacement inside that GC class; GC classes with fewer than `min_pool_per_class`
    pool words are not used; the class of a spike word is drawn in proportion to the pool). Per copy number: n_rep
    replicates of n_words spike words. Each replicate is one word class of panel.panel_dosage (multiplicity 1,
    1 unit, estimator ratio_of_sums) against the denominator words: expected estimate = c.
    Cell (one per copy number) = share of the replicates within +-rel_tol of c; the gate asks >= POS_MIN per cell.
    What it does not test: reads lost by a MAPQ filter at multi-copy loci (the pool is single-copy), word
    specificity, and sequence divergence between copies. Sensitivity: SPIKE_SENSITIVITY (written in every table row).
    Returns (cells, table)."""
    gc, counts = np.asarray(gc, np.int64), np.asarray(counts, float)
    rng = np.random.default_rng(seed)
    ok = np.isfinite(counts)
    if groups is None:
        pool = rng.random(gc.size) < pool_share
    else:
        u, inv = np.unique(np.asarray(groups), return_inverse=True)
        pool = (rng.random(u.size) < pool_share)[inv]
    pool &= ok
    den = ~pool & ok
    if pool.sum() < min_pool_per_class or den.sum() < min_pool_per_class:
        return NotTested(f"control set {control_set}: {int(pool.sum())} pool words / {int(den.sum())} denominator words "
                         "{missing runtime dependency: too few control words}"), pd.DataFrame()
    pidx = np.flatnonzero(pool)
    pgc = gc[pidx]
    cls, n_cls = np.unique(pgc, return_counts=True)
    cls, n_cls = cls[n_cls >= min_pool_per_class], n_cls[n_cls >= min_pool_per_class]
    if not cls.size:
        return NotTested(f"control set {control_set}: no GC class with >= {min_pool_per_class} pool words "
                         "{missing runtime dependency: too few control words}"), pd.DataFrame()
    members = {int(c): pidx[pgc == c] for c in cls}
    wrows, N = [], []
    for c in copy_numbers:
        for r in range(n_rep):
            g = rng.choice(cls, n_words, p=n_cls / n_cls.sum())
            n = np.empty(n_words, float)
            for cl in np.unique(g):
                sel = np.flatnonzero(g == cl)
                pick = rng.choice(members[int(cl)], (sel.size, c), replace=True)
                n[sel] = counts[pick].sum(axis=1)
            wrows.append(pd.DataFrame(dict(kmer_int=np.zeros(n_words, np.uint64), word_class=f"POS-spike_x{c}_rep{r + 1}",
                                           multiplicity=1.0, gc_count=g)))
            N.append(n)
    words = pd.concat(wrows, ignore_index=True)
    est, _d, _s = panel_dosage(words, np.concatenate(N), {control_set or "controls": (gc[den], counts[den])}, k=k, sample=sample,
                               gc_model=gc_model, gc_model_kw=gc_model_kw, read_source="full", policy=policy, n_boot=0)
    e = est[est.estimator == "ratio_of_sums"].copy()
    e["copy_number_planted"] = e.target.str.extract(r"_x(\d+)_rep")[0].astype(int)
    e["recovered_ratio"] = e.estimate / e.copy_number_planted
    e["within_tolerance"] = (e.recovered_ratio - 1).abs() <= rel_tol
    rows, cells = [], []
    for c, g in e.groupby("copy_number_planted"):
        share = float(g.within_tolerance.mean())
        rows.append(dict(sample=sample, policy=policy, control_set=control_set, copy_number_planted=int(c), n_replicates=len(g),
                         n_words_per_replicate=n_words, n_within_tolerance=int(g.within_tolerance.sum()), share_within_tolerance=share,
                         rel_tol=rel_tol, recovered_ratio_min=float(g.recovered_ratio.min()), recovered_ratio_median=float(g.recovered_ratio.median()),
                         recovered_ratio_max=float(g.recovered_ratio.max()), n_pool_words=int(pool.sum()), n_denominator_words=int(den.sum()),
                         n_gc_classes_used=int(cls.size), control_depth_global=float(g.control_depth_global.iloc[0]), seed=seed,
                         estimand="POS- composite spike: share of replicates whose ratio-of-sums estimate is within the tolerance of the planted copy number",
                         sensitivity=SPIKE_SENSITIVITY))
        cells.append(dict(cell=f"{control_set}|POS-spike_x{int(c)}", value=share))
    return cells, pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ C15-C17
class _Carrier:
    __slots__ = ("target_id", "target_class", "target_type", "_lv")

    def __init__(self, target_id, target_class, levels):
        self.target_id, self.target_class, self.target_type, self._lv = target_id, target_class, "gene", dict(levels)

    def level(self, name):
        return self._lv.get(name, "")


class StoredCatalogue:
    """The parts of a markers.Catalogue that the hold-out functions of validation use (carriers, levels, markers.status,
    target_resolution.in_background, _arrays inc_m / inc_t / inc_c sorted by marker), rebuilt from the tables that
    Catalogue.write() stored: marker_candidates.tsv (kmer, status), marker_copy_incidence.tsv, targets.tsv,
    target_resolution.tsv. unit_level: the level whose groups become the carriers (e.g. 'copy' when the stored targets
    are segments of a gene copy: the incidence of the segments of one copy is summed). extra_levels:
    {level name: function(carrier id, first stored row of that carrier) -> label}."""

    def __init__(self, markers, inc, targets, resolution=None, unit_level=None, extra_levels=None, level_order=None):
        t = targets[targets.target_type != "context"].copy() if "target_type" in targets else targets.copy()
        lev_cols = [c for c in t.columns if c.startswith("level:")]
        unit = t[f"level:{unit_level}"].astype(str) if unit_level else t.target_id.astype(str)
        t["_unit"] = unit
        first = t.drop_duplicates("_unit").set_index("_unit")
        ids = sorted(first.index)
        in_bg = {}
        if resolution is not None and "in_background" in resolution:
            rb = resolution.assign(_unit=resolution.target_id.map(dict(zip(t.target_id, t._unit))))
            in_bg = rb.groupby("_unit").in_background.all().to_dict()
        self.levels = tuple(level_order) if level_order else tuple(c[6:] for c in lev_cols)
        self._carriers = []
        for i in ids:
            r = first.loc[i]
            lv = {c[6:]: ("" if pd.isna(r[c]) else str(r[c])) for c in lev_cols}
            if unit_level:
                lv[unit_level] = i
            for name, fn in (extra_levels or {}).items():
                lv[name] = fn(i, r)
            self._carriers.append(_Carrier(i, str(r.target_class), lv))
        self.target_resolution = pd.DataFrame(dict(target_id=ids, in_background=[bool(in_bg.get(i, True)) for i in ids]))
        m = markers.reset_index(drop=True)
        self.markers = m
        mi = pd.Series(np.arange(len(m)), index=m.kmer.to_numpy())
        ti = {i: n for n, i in enumerate(ids)}
        u = inc.target_id.map(dict(zip(t.target_id, t._unit)))
        if u.isna().any():
            raise ValueError("incidence rows name targets that are not in the target table")
        d = pd.DataFrame(dict(m=mi.reindex(inc.kmer.to_numpy()).to_numpy(), t=u.map(ti).to_numpy(), c=inc["count"].to_numpy()))
        if d.m.isna().any():
            raise ValueError("incidence rows name words that are not in the marker table")
        d = d.astype(np.int64).groupby(["m", "t"], sort=True).c.sum().reset_index()
        self._arrays = dict(inc_m=d.m.to_numpy(np.int64), inc_t=d.t.to_numpy(np.int64), inc_c=d.c.to_numpy(np.int64))
        self.manifest = {}

    @property
    def carriers(self):
        return self._carriers

    @classmethod
    def from_dir(cls, panel_dir, **kw):
        p = lambda n: os.path.join(panel_dir, n)
        m = pd.read_csv(p("marker_candidates.tsv"), sep="\t", usecols=["kmer", "status"], dtype=str)
        inc = pd.read_csv(p("marker_copy_incidence.tsv"), sep="\t", usecols=["kmer", "target_id", "count"],
                          dtype={"kmer": str, "target_id": str, "count": np.int64})
        t = pd.read_csv(p("targets.tsv"), sep="\t", dtype=str).fillna("")
        res = pd.read_csv(p("target_resolution.tsv"), sep="\t", usecols=["target_id", "in_background"]) if os.path.exists(p("target_resolution.tsv")) else None
        return cls(m, inc, t, res, **kw)


def _own_word_share(cat, level):
    """Per carrier: clean words carried, and how many of them at least one OTHER copy of its group carries (the share of
    a copy that a panel built without it still sees)."""
    a = cat._arrays
    gid, _names = validation._group_ids(cat, level)
    clean = cat.markers.status.isin(["ACCEPT", "SHARED"]).to_numpy()
    ok = clean[a["inc_m"]] & (gid[a["inc_t"]] >= 0)
    m, t = a["inc_m"][ok], a["inc_t"][ok]
    key = m * (gid.max() + 2) + gid[t]
    _u, inv, n = np.unique(key, return_inverse=True, return_counts=True)
    shared = n[inv] > 1
    nT = len(cat.carriers)
    return np.bincount(t, minlength=nT), np.bincount(t[shared], minlength=nT)


def leave_copy_out_table(cat, level, min_members=2):
    """validation.leave_copy_out + two columns: n_ACCEPT_SHARED_words_of_copy, share_of_copy_words_in_another_copy."""
    d = validation.leave_copy_out(cat, level, min_members)
    if not len(d):
        return d
    own, shared = _own_word_share(cat, level)
    pos = {t.target_id: i for i, t in enumerate(cat.carriers)}
    i = d.held_out_copy.map(pos).to_numpy()
    d["n_ACCEPT_SHARED_words_of_copy"] = own[i]
    d["share_of_copy_words_in_another_copy"] = np.where(own[i] > 0, shared[i] / np.maximum(own[i], 1), np.nan).round(4)
    d["scope_note"] = COVERAGE_ONLY_NOTE if d.group.nunique() == 1 else ""
    return d


def leave_group_out_table(cat, level, **kw):
    d = validation.leave_group_out(cat, level, **kw)
    d["scope_note"] = COVERAGE_ONLY_NOTE if len(d) and d.group.nunique() == 1 else ""
    d["n_holdout_sets_run"] = d.attrs.get("n_holdout_sets_run", np.nan)
    d["n_holdout_sets_not_run"] = d.attrs.get("n_holdout_sets_not_run", np.nan)
    return d


def leave_lineage_out_table(cat, level, lineage_level, **kw):
    d = validation.leave_lineage_out(cat, level, lineage_level, **kw)
    d["scope_note"] = COVERAGE_ONLY_NOTE if len(d) and d.group.nunique() == 1 else ""
    d["n_holdout_sets_run"] = d.attrs.get("n_holdout_sets_run", np.nan)
    d["n_holdout_sets_not_run"] = d.attrs.get("n_holdout_sets_not_run", np.nan)
    return d


def holdout_status(table: pd.DataFrame, what):
    """('RUN', summary) when the table has at least one row with a number; NotTested otherwise (e.g. one member only)."""
    if table is None or not len(table):
        return NotTested(f"{what}: no hold-out set could be formed (fewer than 2 members or no label at the level) {{definition}}")
    return "RUN", f"{what}: {len(table)} row(s)"


# ------------------------------------------------------------------------------------------------ C18
def filter_record(word_roles: pd.DataFrame, sets: dict):
    """The recorded filters of every word set. sets = {word_class: dict(role, filters=[dict(filter, source, n_in,
    n_kept)], exclusion_mask=<source path or the literal 'none applied'>, n_words_recorded)}. Each word set of the
    word table (role family_panel / control / NEG) is recounted. Returns one row per word set and filter."""
    n_now = word_roles.groupby("word_class").size().to_dict()
    rows = []
    for wc in sorted(n_now):
        s = sets.get(wc)
        if s is None:
            rows.append(dict(word_class=wc, role=str(word_roles.role[word_roles.word_class == wc].iloc[0]), filter="", source="",
                             n_in=np.nan, n_kept=np.nan, exclusion_mask="", n_words_recorded=np.nan, n_words_in_word_table=n_now[wc],
                             record_state="NO_RECORD"))
            continue
        for f in (s.get("filters") or [dict(filter="", source="", n_in=np.nan, n_kept=np.nan)]):
            rows.append(dict(word_class=wc, role=s.get("role", ""), filter=f.get("filter", ""), source=f.get("source", ""),
                             n_in=f.get("n_in", np.nan), n_kept=f.get("n_kept", np.nan), exclusion_mask=s.get("exclusion_mask", ""),
                             n_words_recorded=s.get("n_words_recorded", np.nan), n_words_in_word_table=n_now[wc], record_state=""))
    d = pd.DataFrame(rows)
    for wc, g in d.groupby("word_class"):
        if (g.record_state == "NO_RECORD").any():
            continue
        st = []
        if not (g["filter"].astype(str).str.strip() != "").all() or not (g.source.astype(str).str.strip() != "").all():
            st.append("FILTER_OR_SOURCE_NOT_NAMED")
        if not str(g.exclusion_mask.iloc[0]).strip():
            st.append("EXCLUSION_MASK_NOT_STATED")
        if not (pd.notna(g.n_words_recorded.iloc[0]) and int(g.n_words_recorded.iloc[0]) == int(g.n_words_in_word_table.iloc[0])):
            st.append("WORD_COUNT_DIFFERS_FROM_RECORD")
        d.loc[g.index, "record_state"] = ";".join(st) if st else "RECORDED"
    return d


def check_filter_record(record: pd.DataFrame, word_classes=None):
    """('RUN', summary) when every word set asked is RECORDED (filters named with their source, the exclusion mask
    stated - a source or 'none applied' - and the recorded word count equal to the word table); NotTested otherwise."""
    r = record if word_classes is None else record[record.word_class.isin(list(word_classes))]
    asked = set(word_classes) if word_classes is not None else set(r.word_class)
    missing = asked - set(r.word_class)
    bad = r[r.record_state != "RECORDED"].drop_duplicates("word_class")
    if missing or len(bad):
        txt = "; ".join([f"{w}: NO_RECORD" for w in sorted(missing)] + [f"{x.word_class}: {x.record_state}" for x in bad.itertuples()])
        return NotTested(f"filters not recorded for {len(missing) + len(bad)} word set(s) ({txt[:300]}) {{missing runtime dependency: filter record}}")
    n_none = int((r.drop_duplicates("word_class").exclusion_mask == "none applied").sum())
    return "RUN", f"{r.word_class.nunique()} word set(s) recorded; exclusion mask 'none applied' for {n_none} of them"
