"""KWeave default follow-up of NOT_FOUND / LOW_SIGNAL rows (written in lane WL73, 2026-12-07; part of the package since the
branch review-2026-12-08, nkmer 0.4.0; called by nkmer.report.result_report). Author, 7 Dec 2026: "plug this into Kweave for the low counts ... if we can do this by default. and if its
CC aware also." (decisions D81-flank-junction-readpass, KWeave-default-flank-junction-CC).

For every fish x target row whose result state is NOT_FOUND or LOW_SIGNAL (state names of nkmer.result_state, lane WL70):
  1. per-copy words          which assembled copies carry found words (phase-1 logic, wl73_lib.fish_copy_rows)
  2. flank tiling words      single-copy words every `step` bp across the target span + flanks: the profile shows where the
                             signal stops (covered / not covered tiles, runs of not-covered tiles, breakpoint intervals)
  3. junction words          breakpoints from soft-clipped reads at the edges of a not-covered run; words that join the left
                             flank to the right flank (result_state.junction_words); counted in the kept records.
                             Found at control dosage -> NOT_FOUND_JUNCTION_SUPPORTED (thresholds = result_state.Params)
  4. CC-aware report         broodstock family / network component of each flagged row, how many members share the state,
                             within-family dosage comparison. DESCRIPTIVE ONLY: no inheritance, no genotype is inferred.

One counting pass: `followup_plan()` gives, BEFORE the pass, the tiling words to add to the word union and the regions whose
records are kept (engine CramSource keep_slice / stream.BaitExtractor). Junction words depend on the fish (breakpoints), so
they are counted afterwards in the kept records: the CRAM is not read a second time.

Trigger (decision KWeave-trigger-cohort-wide, 7 Dec 2026): a row starts the follow-up only when its target is flagged
(NOT_FOUND or LOW_SIGNAL) in fewer than half of the fish of the table; a target low in most fish gets a class-level note
(result_state.class_notes) instead. Rows in LOW_RELATIVE_TO_COHORT do not start it (they are not low counts); they are in
the CC-aware report. See trigger_table().

The interval rule (covered-tile share <= 0.2, at most 3 covered tiles in a row, no stretch without a decision over 10 kb)
and the depth guard (flank word mean < 3 and interval < 10 kb -> NOT_DECIDABLE_AT_DEPTH) are chosen values; the interval
rule, the 3-tile cap and the 10-kb limit were chosen after seeing the cohort data (decisions
WL73-interval-rule-covered-tile-share, WL73-v3-interval-guards, WL73-v4-depth-guard). The chance check is an
independent-tile binomial redraw (decision WL73-v3-chance-method): a floor for sampling chance, without information at a
flank not-covered share under about 0.10; it is not a model of sequence differences that span several tiles.

Words: "found" / "not found" only; dosage, not copy number; no gain / loss is inferred.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from . import core
from . import result_state as RS

TRIGGER_STATES = ("NOT_FOUND", "LOW_SIGNAL")
FLAGGED_STATES = ("NOT_FOUND", "NOT_FOUND_JUNCTION_SUPPORTED", "LOW_SIGNAL", "LOW_RELATIVE_TO_COHORT")
MAX_FLAGGED_SHARE = 0.5        # decision KWeave-trigger-cohort-wide: follow a row only when its target is flagged in fewer than half the fish
MIN_FISH_FOR_SHARE_RULE = 3    # with 1 or 2 fish a flagged row can never be "fewer than half": the share rule is not evaluated
K = 31


# ---------------------------------------------------------------------------------------------- 0. trigger
def triggered(states: pd.DataFrame, state_col="result_state"):
    """Rows in a trigger state (NOT_FOUND or LOW_SIGNAL), before the cohort-wide rule: see trigger_table()."""
    return states[states[state_col].isin(TRIGGER_STATES)].copy()


def trigger_table(states: pd.DataFrame, state_col="result_state", max_flagged_share=MAX_FLAGGED_SHARE,
                  min_fish=MIN_FISH_FOR_SHARE_RULE):
    """The rows in a trigger state with the cohort-wide rule applied. Adds target_n_fish, target_n_in_trigger_state,
    target_share_in_trigger_state and trigger (bool) + trigger_reason. A row is followed when the share of fish of its
    target in a trigger state is < max_flagged_share; a target with fewer than min_fish fish in the table is followed and
    marked COHORT_TOO_SMALL_FOR_SHARE_RULE; max_flagged_share=None switches the rule off."""
    t = triggered(states, state_col)
    n = states.groupby("target").size()
    k = t.groupby("target").size()
    t["target_n_fish"] = t.target.map(n).astype(int)
    t["target_n_in_trigger_state"] = t.target.map(k).astype(int)
    t["target_share_in_trigger_state"] = t.target_n_in_trigger_state / t.target_n_fish
    if max_flagged_share is None:
        t["trigger"], t["trigger_reason"] = True, "share rule switched off"
        return t
    small = t.target_n_fish < min_fish
    ok = small | (t.target_share_in_trigger_state < max_flagged_share)
    t["trigger"] = ok
    t["trigger_reason"] = np.where(small, "COHORT_TOO_SMALL_FOR_SHARE_RULE", np.where(
        ok, "target in a trigger state in fewer than half of the fish",
        "target in a trigger state in at least half of the fish: class-level note, no default follow-up"))
    return t


# ---------------------------------------------------------------------------------------------- 2. flank tiling words
def reference_counter(fasta, k=K, threads=2, log=None):
    """callable(uint64 canonical k-mers) -> occurrences in `fasta` (engine scan; reference side, no read is opened)."""
    def count(kmers):
        idx = core.KmerIndex(kmers)
        res = core.scan_sequences(core.iter_fasta(fasta), k, idx, want_pos=False, threads=threads, log=log)
        return res.counts[np.searchsorted(idx.kmers, np.asarray(kmers, np.uint64))]
    return count


def tiling_candidates(seq, start0, k=K, step=200, stride=8, allow_softmasked=False):
    """Candidate words of a region: window starts every `stride` bp; A/C/G/T only; upper case only unless allow_softmasked.
    Returns DataFrame pos0 (contig coordinate), tile (index of the step-bp tile), kmer_int (canonical), softmasked."""
    raw = core.as_bytes(seq)
    up = raw.upper()
    km, pos = core.kmers_of(up, k)
    keep = (pos % stride) == 0
    km, pos = km[keep], pos[keep]
    low = np.frombuffer(raw, np.uint8) >= 97
    cs = np.concatenate([[0], np.cumsum(low)])
    soft = (cs[pos + k] - cs[pos]) > 0
    d = pd.DataFrame(dict(pos0=pos + int(start0), tile=pos // step, kmer_int=km, softmasked=soft))
    return d if allow_softmasked else d[~d.softmasked].reset_index(drop=True)


def flank_tiling_words(seq, contig, start0, count_in_reference, k=K, step=200, per_tile=3, stride=8, allow_softmasked=False,
                       exclude_kmers=None):
    """Single-copy tiling words: per step-bp tile up to `per_tile` words that occur exactly once in the reference
    (count_in_reference) and do not overlap each other. exclude_kmers: words not to use (e.g. the panel words).
    Returns (words, tiles): words = contig, pos0, tile, tile_start0, kmer_int, softmasked; tiles = one row per tile of the
    region with n_words (0 = no single-copy word: the tile is 'not testable')."""
    c = tiling_candidates(seq, start0, k, step, stride, allow_softmasked)
    c = c.drop_duplicates("kmer_int", keep=False)
    if exclude_kmers is not None and len(c):
        c = c[~np.isin(c.kmer_int.to_numpy(np.uint64), np.asarray(exclude_kmers, np.uint64))]
    n = np.asarray(count_in_reference(c.kmer_int.to_numpy(np.uint64))) if len(c) else np.zeros(0, int)
    c = c[n == 1].sort_values("pos0")
    rows = []
    for t, g in c.groupby("tile", sort=True):
        last, m = -10 ** 12, 0
        for r in g.itertuples():
            if r.pos0 - last >= k and m < per_tile:
                rows.append(r.Index)
                last, m = r.pos0, m + 1
    w = c.loc[rows].copy()
    w.insert(0, "contig", contig)
    w["tile_start0"] = int(start0) + w.tile * step
    n_tiles = (len(core.as_bytes(seq)) + step - 1) // step
    tiles = pd.DataFrame(dict(contig=contig, tile=np.arange(n_tiles), tile_start0=int(start0) + np.arange(n_tiles) * step))
    tiles["tile_end"] = np.minimum(tiles.tile_start0 + step, int(start0) + len(core.as_bytes(seq)))
    tiles["n_words"] = w.groupby("tile").size().reindex(tiles.tile).fillna(0).astype(int).to_numpy()
    return w.reset_index(drop=True), tiles


def followup_plan(targets: pd.DataFrame, reference, count_in_reference, pad=300_000, k=K, step=200, per_tile=3, exclude_kmers=None):
    """BEFORE the counting pass. targets: target, contig, start0, end (one row per assembled copy / interval; the rows of one
    target on one contig are joined into a span). Returns dict(words=tiling words of every target span +- pad (with column
    target), tiles, regions=[(contig, start0, end)] whose records the pass keeps, spans=table)."""
    fai = core.read_fai(str(reference))
    W, T, regs, spans = [], [], [], []
    for (tgt, contig), g in targets.groupby(["target", "contig"], sort=False):
        s, e = max(0, int(g.start0.min()) - pad), min(fai[contig][0], int(g.end.max()) + pad)
        seq = core.fetch(str(reference), fai, contig, s, e)
        w, t = flank_tiling_words(seq, contig, s, count_in_reference, k, step, per_tile, exclude_kmers=exclude_kmers)
        w.insert(0, "target", tgt)
        t.insert(0, "target", tgt)
        W.append(w)
        T.append(t)
        regs.append((contig, s, e))
        spans.append(dict(target=tgt, contig=contig, span_start0=s, span_end=e, target_start0=int(g.start0.min()), target_end=int(g.end.max()),
                          n_tiles=len(t), n_tiles_with_words=int((t.n_words > 0).sum()), n_words=len(w)))
    return dict(words=pd.concat(W, ignore_index=True), tiles=pd.concat(T, ignore_index=True), regions=regs, spans=pd.DataFrame(spans))


def count_words_in_records(records, kmers, k=K, batch_reads=5000, drop_flags=0x900):
    """Counts of `kmers` (uint64 canonical) in the SEQ of records (flag, ref, pos0, mapq, cigar, seq, ...) or of plain sequences.
    Every record once; records with a drop flag are skipped. Returns counts aligned to `kmers`."""
    kmers = np.asarray(kmers, np.uint64)
    idx = core.KmerIndex(kmers)
    cnt = np.zeros(len(idx), np.int64)
    buf = []

    def flush():
        if buf:
            km, ok = core.canonical_kmers(core.encode(b"N".join(buf)), k)
            pos, ci = idx.lookup(km)
            if pos.size:
                ci = ci[ok[pos]]
                np.add.at(cnt, ci, 1)
            buf.clear()
    for r in records:
        if isinstance(r, (bytes, str)):
            s = core.as_bytes(r)
        else:
            if r[0] & drop_flags:
                continue
            s = core.as_bytes(r[5])
        if len(s) >= k:
            buf.append(s.upper())
            if len(buf) >= batch_reads:
                flush()
    flush()
    return cnt[np.searchsorted(idx.kmers, kmers)] if kmers.size else np.zeros(0, np.int64)


def informative_tiles(words: pd.DataFrame, comparison_counts, tiles: pd.DataFrame, min_share=0.5, found_min=1):
    """Tiles that the comparison fish cover (fish of the same run whose state for the target is not flagged): a tile is
    informative when at least min_share of the comparison fish have a found word in it. A tile that the comparison fish do
    not cover either says nothing about the flagged fish (the cohort differs from the assembly there).
    comparison_counts: list of count arrays aligned to words. Returns bool array aligned to tiles (all True without comparison)."""
    if not comparison_counts:
        return np.ones(len(tiles), bool)
    cov = np.zeros(len(tiles), float)
    for c in comparison_counts:
        f = pd.Series(np.asarray(c) >= found_min).groupby(words.tile.to_numpy()).any()
        cov += f.reindex(tiles.tile).fillna(False).to_numpy(float)
    return cov / len(comparison_counts) >= min_share


def tile_profile(words: pd.DataFrame, counts, tiles: pd.DataFrame, control_depth, found_min=1, informative=None):
    """Covered / not-covered profile. words (flank_tiling_words) with counts aligned; one row per tile:
    n_words, n_found, sum_count, dosage (mean count / control depth), state covered / not covered / not testable (no word) /
    not informative (not covered here and not covered in the comparison fish: informative_tiles())."""
    w = words.assign(count=np.asarray(counts, float))
    g = w.groupby("tile").agg(n_found=("count", lambda x: int((x >= found_min).sum())), sum_count=("count", "sum"), mean_count=("count", "mean"),
                              first_word_pos0=("pos0", "min"), last_word_pos0=("pos0", "max"))
    p = tiles.merge(g, left_on="tile", right_index=True, how="left")
    p["n_found"] = p.n_found.fillna(0).astype(int)
    p["sum_count"] = p.sum_count.fillna(0)
    p["dosage"] = p.mean_count / control_depth if control_depth else np.nan
    p["state"] = np.where(p.n_words == 0, "not testable", np.where(p.n_found > 0, "covered", "not covered"))
    if informative is not None:
        p["informative"] = np.asarray(informative, bool)
        p.loc[(p.state == "not covered") & ~p.informative, "state"] = "not informative"
    return p


MAX_COVERED_RUN = 3            # tiles: a longer run of covered tiles inside always splits an interval
MAX_NO_DECISION_BP = 10_000    # bp: a longer stretch without a decision (not testable / not informative) splits runs and intervals


def _barriers(profile, st, max_covered_run=MAX_COVERED_RUN, max_no_decision_bp=MAX_NO_DECISION_BP):
    """bool per tile: True where a run / interval must break. (1) every tile of a stretch of consecutive tiles without a
    decision (state not 'covered' / 'not covered') longer than max_no_decision_bp; (2) every tile of a run of more than
    max_covered_run covered tiles (tiles without a decision between two covered tiles do not end the covered run)."""
    n = len(st)
    bar = np.zeros(n, bool)
    dec = (st == "covered") | (st == "not covered")
    width = (profile.tile_end.to_numpy() - profile.tile_start0.to_numpy()).astype(float)
    i = 0
    while i < n:
        if dec[i]:
            i += 1
            continue
        j = i
        while j < n and not dec[j]:
            j += 1
        if max_no_decision_bp is not None and width[i:j].sum() > max_no_decision_bp:
            bar[i:j] = True
        i = j
    if max_covered_run is not None:
        idx = np.flatnonzero(dec)
        cov = st[idx] == "covered"
        a = 0
        while a < len(idx):
            if not cov[a]:
                a += 1
                continue
            b = a
            while b < len(idx) and cov[b] and not bar[idx[a]:idx[b] + 1].any():
                b += 1
            if b - a > max_covered_run:
                bar[idx[a]:idx[b - 1] + 1] = True
            a = max(b, a + 1)
    return bar


def _row(profile, st, w, found, i, j, k, found_min, min_tiles):
    """One run / interval row for the tiles [i, j) (first and last tile not covered)."""
    last = j - 1
    a, b = int(profile.tile_start0.iloc[i]), int(profile.tile_end.iloc[last])
    inside = w[(w.pos0 >= a) & (w.pos0 < b)]
    lf, rf = found[found.pos0 < a], found[found.pos0 >= b]
    s_ = st[i:j]
    dec = (s_ == "covered") | (s_ == "not covered")
    width = (profile.tile_end.iloc[i:j].to_numpy() - profile.tile_start0.iloc[i:j].to_numpy()).astype(float)
    nd, cur, cv, curc = 0.0, 0.0, 0, 0
    for d, x, wd in zip(dec, s_, width):
        cur = 0.0 if d else cur + wd
        nd = max(nd, cur)
        if d:
            curc = curc + 1 if x == "covered" else 0
            cv = max(cv, curc)
    code = "".join("n" if x == "not covered" else ("c" if x == "covered" else "") for x in s_)
    return dict(contig=profile.contig.iloc[i], first_tile=int(profile.tile.iloc[i]), last_tile=int(profile.tile.iloc[last]),
                n_tiles_not_covered=int((s_ == "not covered").sum()), n_tiles_covered_inside=int((s_ == "covered").sum()),
                n_strict_runs_inside=int(sum(len(q) >= min_tiles for q in code.split("c"))),
                run_start0=a, run_end=b, run_bp=b - a, n_tiles=int(j - i), n_tiles_with_decision=int(dec.sum()),
                tested_tile_density=float(dec.mean()), longest_stretch_without_decision_bp=int(nd), longest_covered_run_tiles=int(cv),
                n_words_in_run=len(inside), n_words_found_in_run=int((inside["count"] >= found_min).sum()),
                left_breakpoint_min=int(lf.pos0.max() + k) if len(lf) else np.nan, left_breakpoint_max=int(inside.pos0.min()) if len(inside) else a,
                right_breakpoint_min=int(inside.pos0.max() + k) if len(inside) else b, right_breakpoint_max=int(rf.pos0.min()) if len(rf) else np.nan,
                reaches_region_start=len(lf) == 0, reaches_region_end=len(rf) == 0)


def not_covered_runs(profile: pd.DataFrame, words: pd.DataFrame, counts, min_tiles=5, k=K, found_min=1, max_covered_inside=0,
                     max_no_decision_bp=MAX_NO_DECISION_BP):
    """STRICT runs of not-covered tiles: no covered tile inside; tiles without a decision (no word, or not informative) do
    not break a run unless they form a stretch longer than max_no_decision_bp; a run needs >= min_tiles not-covered tiles.
    Per run: first / last not-covered tile, n_tiles_with_decision and tested_tile_density (tiles with a decision / tiles of
    the run), and the breakpoint INTERVALS from the words: the left breakpoint lies between the end of the last found word
    left of the run and the start of the first not-found word of the run (same on the right). Coordinates 0-based."""
    st = profile.state.to_numpy()
    bar = _barriers(profile, st, None, max_no_decision_bp)
    w = words.assign(count=np.asarray(counts, float)).sort_values("pos0")
    found = w[w["count"] >= found_min]
    runs, i, n = [], 0, len(st)
    while i < n:
        if st[i] != "not covered":
            i += 1
            continue
        j, last_nc, n_nc = i, i, 0
        while j < n and st[j] != "covered" and not bar[j]:
            if st[j] == "not covered":
                last_nc, n_nc = j, n_nc + 1
            j += 1
        if n_nc >= min_tiles:
            row = _row(profile, st, w, found, i, last_nc + 1, k, found_min, min_tiles)
            del row["n_tiles_covered_inside"], row["n_strict_runs_inside"], row["longest_covered_run_tiles"]
            runs.append(row)
        i = max(j, i + 1)
    return pd.DataFrame(runs)


def interval_segments(st, bar, min_tiles=5, max_covered_share=0.2):
    """Tile index pairs [i, j) of the not-covered intervals. Inside each block between barriers: a not-covered tile scores
    +1, a covered tile -(1 - max_covered_share) / max_covered_share, other tiles 0; the maximal-scoring segments with score
    >= min_tiles are kept; neighbours of one block are joined while covered tiles stay <= max_covered_share of the tiles
    with a decision in the joined span."""
    pen = (1.0 - max_covered_share) / max_covered_share if max_covered_share > 0 else np.inf        # 0 = no covered tile inside
    sc = np.where(st == "not covered", 1.0, np.where(st == "covered", -pen, 0.0))
    n = len(st)
    blocks, i = [], 0
    while i < n:
        if bar[i]:
            i += 1
            continue
        j = i
        while j < n and not bar[j]:
            j += 1
        blocks.append((i, j))
        i = j
    out = []
    for blo, bhi in blocks:
        segs, todo = [], [(blo, bhi)]
        while todo:
            lo, hi = todo.pop()
            best, cur, a, bi, bj = 0.0, 0.0, lo, lo, lo
            for q in range(lo, hi):
                if cur <= 0:
                    cur, a = 0.0, q
                cur += sc[q]
                if cur > best:
                    best, bi, bj = cur, a, q + 1
            if best < min_tiles:
                continue
            while st[bi] != "not covered":
                bi += 1
            segs.append((bi, bj))
            todo += [(lo, bi), (bj, hi)]
        segs = sorted(segs)
        q = 0
        while q + 1 < len(segs):
            u = st[segs[q][0]:segs[q + 1][1]]
            ncov, nnc = int((u == "covered").sum()), int((u == "not covered").sum())
            if ncov <= max_covered_share * (ncov + nnc):
                segs[q:q + 2] = [(segs[q][0], segs[q + 1][1])]
                q = max(q - 1, 0)
            else:
                q += 1
        out += segs
    return out


def not_covered_intervals(profile: pd.DataFrame, words: pd.DataFrame, counts, min_tiles=5, max_covered_share=0.2, k=K, found_min=1,
                          comparison_counts=None, high_factor=3.0, max_covered_run=MAX_COVERED_RUN, max_no_decision_bp=MAX_NO_DECISION_BP):
    """Not-covered INTERVALS: like not_covered_runs, but a few covered tiles inside do not split the interval (single reads of
    repeats, words that are high-count in the comparison fish). Rule = interval_segments(): scoring + joining at
    max_covered_share, with two hard limits that always split: a run of more than max_covered_run covered tiles, and a
    stretch without a decision longer than max_no_decision_bp. An interval with no covered tile inside is a strict run.
    Columns of not_covered_runs plus n_tiles_covered_inside, n_strict_runs_inside, longest_covered_run_tiles and, with
    comparison_counts (count arrays aligned to words), n_covered_tiles_high_count_in_comparison: covered tiles inside whose
    found words have, as tile median, median(count / median positive count of the fish) >= high_factor over the comparison
    fish (descriptive; not part of the rule). Coordinates 0-based."""
    st = profile.state.to_numpy()
    bar = _barriers(profile, st, max_covered_run, max_no_decision_bp)
    w = words.assign(count=np.asarray(counts, float)).sort_values("pos0")
    found = w[w["count"] >= found_min]
    rel = None
    if comparison_counts:
        cc = [np.asarray(c, float) for c in comparison_counts]
        rel = pd.Series(np.median(np.stack([c / (np.median(c[c > 0]) if (c > 0).any() else 1.0) for c in cc]), axis=0), index=words.index)
    rows = []
    for i, j in interval_segments(st, bar, min_tiles, max_covered_share):
        row = _row(profile, st, w, found, i, j, k, found_min, min_tiles)
        if rel is not None:
            cov = profile.tile.iloc[i:j][st[i:j] == "covered"].to_numpy()
            inside = w[(w.pos0 >= row["run_start0"]) & (w.pos0 < row["run_end"])]
            fi = inside[inside["count"] >= found_min]
            hi_t = fi.assign(rel=rel.reindex(fi.index).to_numpy()).groupby("tile").rel.median()
            row["n_covered_tiles_high_count_in_comparison"] = int((hi_t.reindex(cov).fillna(0) >= high_factor).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def chance_intervals(profile: pd.DataFrame, exclude=None, min_tiles=5, max_covered_share=0.2, n_sim=200, seed=20261207,
                     max_covered_run=MAX_COVERED_RUN, max_no_decision_bp=MAX_NO_DECISION_BP):
    """Depth-aware chance check for one fish: how long are intervals that arise by chance at this fish's own flank rate of
    not-covered tiles?  Flank = tiles with a decision outside `exclude` [(start0, end)] (the fish's intervals at the target).
    Per class of tile (1, 2, >= 3 words) the flank share of not-covered tiles is taken (it falls with depth: a fish with low
    flank word depth has a high share); every tile with a decision of the profile is then redrawn n_sim times as an independent
    binomial draw at that share (numpy default_rng(seed)); tiles without a decision stay; the interval rule is run on each
    draw.
    Returns dict(flank_not_covered_share, chance_interval_bp_p99, chance_interval_bp_max, chance_share_of_draws_with_an_interval,
    chance_n_sim, chance_seed). Independence between tiles is assumed: neighbouring not-covered tiles of one sequence
    difference are not modelled, so this is a floor for chance, not a model of sequence differences."""
    st = profile.state.to_numpy()
    dec = (st == "covered") | (st == "not covered")
    s0, e0 = profile.tile_start0.to_numpy(), profile.tile_end.to_numpy()
    flank = dec.copy()
    for a, b in (exclude or []):
        flank &= ~((s0 < b) & (e0 > a))
    cls = np.minimum(profile.n_words.to_numpy(), 3)
    p = np.zeros(len(st))
    share_all = float((st[flank] == "not covered").mean()) if flank.any() else 0.0
    for c in (1, 2, 3):
        m = flank & (cls == c)
        p[dec & (cls == c)] = (float((st[m] == "not covered").mean()) if m.sum() >= 20 else share_all)
    rng = np.random.default_rng(seed)
    width = e0 - s0
    longest = np.zeros(n_sim)
    for q in range(n_sim):
        sim = st.copy()
        sim[dec] = np.where(rng.random(int(dec.sum())) < p[dec], "not covered", "covered")
        bar = _barriers(profile, sim, max_covered_run, max_no_decision_bp)
        segs = interval_segments(sim, bar, min_tiles, max_covered_share)
        longest[q] = max((e0[j - 1] - s0[i] for i, j in segs), default=0)
    return dict(flank_not_covered_share=share_all, chance_interval_bp_p99=float(np.percentile(longest, 99)), chance_interval_bp_max=float(longest.max()),
                chance_share_of_draws_with_an_interval=float((longest > 0).mean()), chance_n_sim=int(n_sim), chance_seed=int(seed))


def add_chance_columns(intervals: pd.DataFrame, chance: dict):
    """The chance columns on every interval row + not_longer_than_chance (run_bp <= chance_interval_bp_p99)."""
    if not len(intervals):
        return intervals
    d = intervals.assign(**chance)
    d["not_longer_than_chance"] = d.run_bp <= d.chance_interval_bp_p99
    return d


MIN_FLANK_WORD_MEAN = 3.0        # depth guard: below this flank word mean, short intervals are not decidable (chosen, not calibrated)
MIN_INTERVAL_BP_AT_LOW_DEPTH = 10_000
LOW_TESTED_DENSITY = 0.25        # descriptive flag only; used in no rule


def depth_guard(intervals: pd.DataFrame, flank_word_mean, min_flank_word_mean=MIN_FLANK_WORD_MEAN, min_interval_bp=MIN_INTERVAL_BP_AT_LOW_DEPTH,
                low_density=LOW_TESTED_DENSITY):
    """Depth guard on the interval rows of one fish. flank_word_mean = mean count of the fish's flank tiling words.
    interval_state = NOT_DECIDABLE_AT_DEPTH when flank_word_mean < min_flank_word_mean and run_bp < min_interval_bp (at low
    depth short intervals arise at the target by sampling; the independent-tile chance check does not catch them), else
    FOLLOWED. Intervals in NOT_DECIDABLE_AT_DEPTH are reported and not given to the junction search. The two thresholds are
    chosen values, not calibrated. low_tested_density (tested_tile_density < low_density) is a descriptive flag, used in no rule."""
    if not len(intervals):
        return intervals
    d = intervals.copy()
    d["flank_word_mean"] = float(flank_word_mean)
    nd = (float(flank_word_mean) < min_flank_word_mean) & (d.run_bp < min_interval_bp)
    d["interval_state"] = np.where(nd, "NOT_DECIDABLE_AT_DEPTH", "FOLLOWED")
    d["interval_state_reason"] = np.where(nd, f"flank word mean {float(flank_word_mean):.2f} < {min_flank_word_mean:g} and interval shorter than {min_interval_bp:,} bp", "")
    d["low_tested_density"] = d.tested_tile_density < low_density
    return d


# ---------------------------------------------------------------------------------------------- 3. breakpoints + junction words
def _clips(cigar):
    if not cigar:
        return 0, 0, 0
    left = cigar[0][1] if cigar[0][0] == "S" else 0
    right = cigar[-1][1] if cigar[-1][0] == "S" else 0
    ref = sum(n for op, n in cigar if op in "MDN=X")
    return left, right, ref


def clip_clusters(records, contig, windows, min_clip=20, min_reads=2):
    """Soft-clip positions of the records placed on `contig` inside `windows` [(start0, end)].
    side 'right_clip': the alignment ENDS at position (0-based exclusive) and the clipped bases follow -> a LEFT breakpoint;
    side 'left_clip': the alignment STARTS at position and the clipped bases precede -> a RIGHT breakpoint.
    Returns DataFrame side, position, n_reads, clip_seq (most frequent, longest) for clusters with >= min_reads reads."""
    acc = {}
    for r in records:
        if r[1] != contig or r[2] < 0 or r[0] & 0x904:
            continue
        cl, cr, ref = _clips(r[4])
        seq = core.as_bytes(r[5]).upper()
        if cr >= min_clip:
            p = r[2] + ref
            if any(a <= p <= b for a, b in windows):
                acc.setdefault(("right_clip", p), []).append(seq[len(seq) - cr:])
        if cl >= min_clip:
            p = r[2]
            if any(a <= p <= b for a, b in windows):
                acc.setdefault(("left_clip", p), []).append(seq[:cl])
    rows = []
    for (side, p), seqs in acc.items():
        if len(seqs) >= min_reads:
            # consensus by anchoring at the breakpoint: right clips share a prefix, left clips share a suffix
            key = (lambda s: s[:min_clip]) if side == "right_clip" else (lambda s: s[-min_clip:])
            top = min(Counter(key(s) for s in seqs).items(), key=lambda kv: (-kv[1], kv[0]))[0]        # equal counts: smallest sequence, not the first read
            best = min((s for s in seqs if key(s) == top), key=lambda s: (-len(s), s))
            rows.append(dict(side=side, position=int(p), n_reads=len(seqs), n_reads_same_clip=sum(key(s) == top for s in seqs), clip_seq=best.decode()))
    return pd.DataFrame(rows, columns=["side", "position", "n_reads", "n_reads_same_clip", "clip_seq"]).sort_values(["side", "position"]).reset_index(drop=True)


def place_clip(clip_seq, side, region_seq, region_start0, anchor=25):
    """Place the clipped bases in the region (exact match of `anchor` bases next to the breakpoint, unique occurrence).
    right_clip -> position where the sequence continues (RIGHT breakpoint, 0-based start); left_clip -> position where the
    preceding sequence ends (LEFT breakpoint, 0-based exclusive). Returns (position or None, n_occurrences)."""
    reg = core.as_bytes(region_seq).upper()
    c = core.as_bytes(clip_seq).upper()
    a = min(anchor, len(c))
    probe = c[:a] if side == "right_clip" else c[-a:]
    i = reg.find(probe)
    if i < 0:
        return None, 0
    n = 1 + (reg.find(probe, i + 1) >= 0)
    if n > 1:
        return None, n
    return (region_start0 + i if side == "right_clip" else region_start0 + i + a), 1


def junction_candidates(clusters: pd.DataFrame, region_seq, region_start0, min_segment=200):
    """Pairs (left breakpoint, right breakpoint) of the interval whose words are not found, from the clip clusters: a right-clip cluster at L whose
    clipped bases continue at R > L, or a left-clip cluster at R whose clipped bases end at L < R. The two read sets describe
    the same joint (shifted by the microhomology when the flanks share bases); candidates with the same joint sequence are
    merged. Clusters whose clip is not placed in the region are returned with placed = False (junction words are then taken
    from the clipped bases themselves: 'read-derived')."""
    reg = core.as_bytes(region_seq).upper()
    rows = []
    for c in clusters.itertuples():
        p, n = place_clip(c.clip_seq, c.side, reg, region_start0)
        if p is None:
            rows.append(dict(left_breakpoint=c.position if c.side == "right_clip" else np.nan, right_breakpoint=c.position if c.side == "left_clip" else np.nan,
                             placed=False, clip_occurrences_in_region=n, side=c.side, n_reads=c.n_reads, clip_seq=c.clip_seq, joint=""))
            continue
        L, R = (c.position, p) if c.side == "right_clip" else (p, c.position)
        if R - L < min_segment:
            continue
        joint = (reg[max(0, L - region_start0 - 40):L - region_start0] + reg[R - region_start0:R - region_start0 + 40]).decode()
        rows.append(dict(left_breakpoint=int(L), right_breakpoint=int(R), placed=True, clip_occurrences_in_region=1, side=c.side, n_reads=c.n_reads,
                         clip_seq=c.clip_seq, joint=joint))
    d = pd.DataFrame(rows)
    if not len(d):
        return d
    pl = d[d.placed].copy()
    out = []
    if len(pl):
        # same joint written with a microhomology shift: L - R constant and the joint strings overlap
        pl["seg"] = pl.right_breakpoint - pl.left_breakpoint
        for seg, g in pl.groupby("seg"):
            g = g.sort_values("left_breakpoint")
            groups, cur = [], [g.index[0]]
            for a, b in zip(g.index[:-1], g.index[1:]):
                if g.left_breakpoint[b] - g.left_breakpoint[a] <= 40:
                    cur.append(b)
                else:
                    groups.append(cur)
                    cur = [b]
            groups.append(cur)
            for ix in groups:
                x = g.loc[ix]
                out.append(dict(left_breakpoint=int(x.left_breakpoint.max()), right_breakpoint=int(x.right_breakpoint.max()), segment_bp=int(seg),
                                microhomology_bp=int(x.left_breakpoint.max() - x.left_breakpoint.min()), placed=True,
                                n_reads_right_clip=int(x.n_reads[x.side == "right_clip"].sum()), n_reads_left_clip=int(x.n_reads[x.side == "left_clip"].sum()),
                                n_reads=int(x.n_reads.sum()), clip_seq=""))
    for x in d[~d.placed].itertuples():
        out.append(dict(left_breakpoint=x.left_breakpoint, right_breakpoint=x.right_breakpoint, segment_bp=np.nan, microhomology_bp=np.nan, placed=False,
                        n_reads_right_clip=x.n_reads if x.side == "right_clip" else 0, n_reads_left_clip=x.n_reads if x.side == "left_clip" else 0,
                        n_reads=x.n_reads, clip_seq=x.clip_seq))
    return pd.DataFrame(out).sort_values("n_reads", ascending=False).reset_index(drop=True)


def junction_words_for(candidate, region_seq, region_start0, k=K, min_anchor=5, in_reference=None):
    """Junction words of one candidate (row of junction_candidates), through result_state.junction_words.
    placed: flanks from the assembly. Not placed: assembly flank on the aligned side + the clipped bases (read-derived)."""
    reg = core.as_bytes(region_seq).upper()
    o = lambda p: int(p) - region_start0
    if candidate["placed"]:
        L, R = o(candidate["left_breakpoint"]), o(candidate["right_breakpoint"])
        d = RS.junction_words(reg[max(0, L - k):L], reg[R:R + k], k, min_anchor, in_reference)
        d["source"] = "assembly flanks"
    elif candidate["n_reads_right_clip"]:
        L = o(candidate["left_breakpoint"])
        clip = candidate["clip_seq"].encode()
        if len(clip) < k - min_anchor:
            return pd.DataFrame()
        d = RS.junction_words(reg[max(0, L - k):L], clip[:k], k, min_anchor, in_reference)
        d["source"] = "left assembly flank + clipped bases (read-derived)"
    else:
        R = o(candidate["right_breakpoint"])
        clip = candidate["clip_seq"].encode()
        if len(clip) < k - min_anchor:
            return pd.DataFrame()
        d = RS.junction_words(clip[-k:], reg[R:R + k], k, min_anchor, in_reference)
        d["source"] = "clipped bases (read-derived) + right assembly flank"
    return d


def region_membership(region_seq, k=K):
    """callable(kmers) -> True where the word occurs in the region sequence (cheap reference check of junction words)."""
    km, _ = core.kmers_of(core.as_bytes(region_seq).upper(), k)
    s = np.unique(km)
    return lambda q: np.isin(np.asarray(q, np.uint64), s)


def runs_at_target(runs: pd.DataFrame, target_intervals):
    """The not-covered runs that overlap an assembled copy / interval of the target [(start0, end)]. Other runs of the
    region (the fish differs from the assembly there for another reason) are reported, not followed."""
    if not len(runs) or target_intervals is None:
        return runs
    return runs[[any(a < r.run_end and b > r.run_start0 for a, b in target_intervals) for r in runs.itertuples()]]


def junction_followup(sample, target, records, region_seq, contig, region_start0, runs: pd.DataFrame, control_depth, k=K, edge_pad=500,
                      min_clip=20, min_reads=2, in_reference=None, params: RS.Params = None, target_intervals=None):
    """Breakpoints FIRST, then junction words, for one fish x target. records: the kept records (list; read twice).
    runs: not_covered_runs() of the fish; only the runs at the target are followed (target_intervals). Clip windows = the
    breakpoint intervals of a run +- edge_pad. A candidate counts for the state only when it is PLACED (clipped bases found
    once in the assembly) its left breakpoint lies in the left edge window of a run and its right breakpoint
    in the right edge window of the same or a LATER run at the target (pass not_covered_intervals() rows to reach an interval
    that found words split into several strict runs). Clip clusters that are not placed
    are reported (words built from the clipped bases of the same reads would be circular evidence: never used for the tier).
    Returns dict(clusters, candidates, words (with count), row = result_state.junction_row of the best candidate or None)."""
    P = params or RS.Params()
    runs = runs_at_target(runs, target_intervals)
    wins, pairs = [], []
    for r in runs.itertuples():
        lo = r.left_breakpoint_min if np.isfinite(r.left_breakpoint_min) else r.run_start0
        hi = r.right_breakpoint_max if np.isfinite(r.right_breakpoint_max) else r.run_end
        wins += [(int(lo) - edge_pad, int(r.left_breakpoint_max) + edge_pad), (int(r.right_breakpoint_min) - edge_pad, int(hi) + edge_pad)]
        pairs.append((wins[-2], wins[-1]))
    # edge windows are also paired ACROSS the runs / intervals of the same target (left edge of run i with the right edge of a
    # later run): found words inside one interval of the fish split it into several strict runs
    lefts, rights = [p[0] for p in pairs], [p[1] for p in pairs]
    pairs = [(lw, rw) for i, lw in enumerate(lefts) for rw in rights[i:]]
    out = dict(clusters=pd.DataFrame(), candidates=pd.DataFrame(), words=pd.DataFrame(), row=None)
    if not wins:
        return out
    cl = clip_clusters(records, contig, wins, min_clip, min_reads)
    out["clusters"] = cl
    cand = junction_candidates(cl, region_seq, region_start0) if len(cl) else pd.DataFrame()
    out["candidates"] = cand
    if not len(cand):
        return out
    inref = in_reference or region_membership(region_seq, k)
    best, allw = None, []
    cand["at_run_edges"] = [bool(c.placed and any(lw[0] <= c.left_breakpoint <= lw[1] and rw[0] <= c.right_breakpoint <= rw[1] for lw, rw in pairs))
                            for c in cand.itertuples()]
    out["candidates"] = cand
    for i, c in enumerate(cand.to_dict("records")):
        if not c["at_run_edges"]:
            continue
        w = junction_words_for(c, region_seq, region_start0, k, in_reference=inref)
        if not len(w):
            continue
        w["count"] = count_words_in_records(records, w.kmer_int.to_numpy(np.uint64), k)
        w.insert(0, "candidate", i)
        row = RS.junction_row(sample, target, w["count"].to_numpy(), control_depth)
        row.update(candidate=i, left_breakpoint=c["left_breakpoint"], right_breakpoint=c["right_breakpoint"], segment_bp=c["segment_bp"],
                   microhomology_bp=c["microhomology_bp"], n_clipped_reads=c["n_reads"], junction_word_source=w.source.iloc[0],
                   junction_criteria_met=bool(row["junction_n_words"] >= P.junction_min_words and row["junction_dosage"] >= P.junction_min_dosage
                                              and row["junction_share_words_seen"] >= P.junction_min_share_seen))
        allw.append(w)
        if best is None or (row["junction_criteria_met"], row["junction_dosage"]) > (best["junction_criteria_met"], best["junction_dosage"]):
            best = row
    out["words"] = pd.concat(allw, ignore_index=True) if allw else pd.DataFrame()
    out["row"] = best
    return out


def apply_junction_tier(states: pd.DataFrame, junction: pd.DataFrame, params: RS.Params = None, state_col="result_state"):
    """The junction tier on existing state rows (same rule as result_state.assign_states): a NOT_FOUND row whose junction words
    are >= junction_min_words, seen >= junction_min_share_seen and at >= junction_min_dosage x control depth becomes
    NOT_FOUND_JUNCTION_SUPPORTED. LOW_SIGNAL and every other state keep their state (the junction columns are attached)."""
    P = params or RS.Params()
    cols = ["sample", "target", "junction_n_words", "junction_share_words_seen", "junction_dosage"]
    m = states.drop(columns=[c for c in cols[2:] if c in states.columns]).merge(junction[cols] if junction is not None and len(junction)
                                                                                 else pd.DataFrame(columns=cols), on=["sample", "target"], how="left")
    ok = ((m[state_col] == "NOT_FOUND") & (m.junction_n_words >= P.junction_min_words) & (m.junction_dosage >= P.junction_min_dosage)
          & (m.junction_share_words_seen >= P.junction_min_share_seen))
    m.loc[ok, state_col] = "NOT_FOUND_JUNCTION_SUPPORTED"
    return m


# ---------------------------------------------------------------------------------------------- 4. CC-aware report
def cc_report(states: pd.DataFrame, pedigree: pd.DataFrame, state_col="result_state", dosage_col="dosage_estimate",
              family_col="broodstock_family", cc_col="network_component"):
    """Descriptive only. For every flagged fish x target (NOT_FOUND, NOT_FOUND_JUNCTION_SUPPORTED, LOW_SIGNAL,
    LOW_RELATIVE_TO_COHORT; pedigree=None: every fish reads 'not in pedigree table'):
    its broodstock family and network component (looked up in `pedigree`: sample, family, component; never inferred), how
    many tested members of the family / component have the same state and any flagged state ('F6: 4 of 5'), and the
    within-family dosage: this fish, the family members that are not flagged (n, min, median, max), the cohort median.
    No inheritance and no genotype is inferred."""
    if pedigree is None:
        pedigree = pd.DataFrame(columns=["sample", family_col, cc_col])
    for c in (family_col, cc_col):
        if c not in pedigree.columns:
            pedigree = pedigree.assign(**{c: np.nan})
    s = states.merge(pedigree[["sample", family_col, cc_col]].drop_duplicates("sample"), on="sample", how="left")
    s[family_col] = s[family_col].fillna("not in pedigree table")
    s[cc_col] = s[cc_col].fillna("not in pedigree table")
    s["_flag"] = s[state_col].isin(FLAGGED_STATES)
    rows = []
    for tgt, g in s.groupby("target", sort=False):
        med = float(g[dosage_col].median())
        for x in g[g._flag].itertuples():
            d = dict(sample=x.sample, target=tgt, result_state=getattr(x, state_col), dosage=getattr(x, dosage_col),
                     broodstock_family=getattr(x, family_col), network_component=getattr(x, cc_col), cohort_n_fish=len(g), cohort_median_dosage=med)
            for lab, col in (("family", family_col), ("component", cc_col)):
                v = getattr(x, col)
                if v == "not in pedigree table":
                    d.update({f"{lab}_n_tested": 0, f"{lab}_n_same_state": 0, f"{lab}_n_flagged": 0, f"{lab}_sharing": "not in pedigree table",
                              f"{lab}_members_same_state": "", f"{lab}_members_other_state": ""})
                    continue
                m = g[g[col] == v]
                same = m[m[state_col] == getattr(x, state_col)]
                d.update({f"{lab}_n_tested": len(m), f"{lab}_n_same_state": len(same), f"{lab}_n_flagged": int(m._flag.sum()),
                          f"{lab}_sharing": f"{v}: {len(same)} of {len(m)} {getattr(x, state_col)}; {int(m._flag.sum())} of {len(m)} flagged",
                          f"{lab}_members_same_state": ";".join(sorted(same["sample"])),
                          f"{lab}_members_other_state": ";".join(f"{a} ({b}, {c:.3g})" for a, b, c in
                                                                 sorted(zip(m["sample"][m[state_col] != getattr(x, state_col)],
                                                                            m[state_col][m[state_col] != getattr(x, state_col)],
                                                                            m[dosage_col][m[state_col] != getattr(x, state_col)])))})
            fam = g[(g[family_col] == d["broodstock_family"]) & ~g._flag] if d["broodstock_family"] != "not in pedigree table" else g.iloc[0:0]
            d.update(family_not_flagged_n=len(fam), family_not_flagged_dosage_min=float(fam[dosage_col].min()) if len(fam) else np.nan,
                     family_not_flagged_dosage_median=float(fam[dosage_col].median()) if len(fam) else np.nan,
                     family_not_flagged_dosage_max=float(fam[dosage_col].max()) if len(fam) else np.nan,
                     note="descriptive: sharing counts and dosage only; no inheritance or genotype inferred")
            rows.append(d)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- default step
def default_followup(states: pd.DataFrame, plan: dict, tile_counts: dict, records: dict, control_depth: dict, reference, pedigree=None,
                     per_copy=None, params: RS.Params = None, state_col="result_state", min_tiles=5, in_reference=None, k=K, target_intervals=None, max_covered_share=0.2,
                     max_flagged_share=MAX_FLAGGED_SHARE):
    """The default KWeave step, called by the state code after assign_states.
      states         per fish x target rows (sample, target, result_state, dosage_estimate, ...)
      plan           followup_plan() of the run (tiling words were counted in the same pass as the panel)
      tile_counts    {sample: counts aligned to plan['words']}
      records        {sample: list of the kept records of the plan regions} (junction words are counted here)
      control_depth  {sample: control depth of the same pass}
      per_copy       optional callable(sample, target) -> per-copy word rows (wl73_lib.fish_copy_rows)
      target_intervals  optional {(target, contig): [(start0, end)]} of the assembled copies; default = the target span of the plan
    Every NOT_FOUND / LOW_SIGNAL row gets: profile, not-covered runs, junction candidates, junction row; NOT_FOUND rows with
    junction words at control dosage become NOT_FOUND_JUNCTION_SUPPORTED. The junction search runs on the not-covered
    INTERVALS (not_covered_intervals: covered tiles inside tolerated up to max_covered_share), the strict runs are reported.
    Every triggered row that is not followed, or followed in part, gets a row in not_followed with the reason.
    max_flagged_share: the cohort-wide trigger rule of trigger_table() (None = every row in a trigger state is followed).
    Returns dict(states, profiles, runs, intervals, junction, junction_words, clip_clusters, per_copy, cc_report, not_followed)."""
    fai = core.read_fai(str(reference))
    tt = trigger_table(states, state_col, max_flagged_share)
    trig = tt[tt.trigger]
    W, T = plan["words"], plan["tiles"]
    prof, runs_all, ivs_all, jrows, jwords, clus, pc, skipped = [], [], [], [], [], [], [], []
    for x in tt[~tt.trigger].itertuples():
        skipped.append(dict(sample=x.sample, target=x.target, result_state=getattr(x, state_col), followed="not followed",
                            reason=f"{x.trigger_reason} ({x.target_n_in_trigger_state} of {x.target_n_fish} fish)"))
    flagged = {(a, b) for a, b in zip(states["sample"][states[state_col].isin(FLAGGED_STATES)], states.target[states[state_col].isin(FLAGGED_STATES)])}
    for x in trig.itertuples():
        w = W[W.target == x.target]
        if not len(w) or x.sample not in tile_counts:
            skipped.append(dict(sample=x.sample, target=x.target, result_state=getattr(x, state_col), followed="not followed",
                                reason="no tiling words for the target in the plan" if not len(w) else "no tiling word counts for the fish"))
            continue
        if not len(records.get(x.sample, [])):
            skipped.append(dict(sample=x.sample, target=x.target, result_state=getattr(x, state_col), followed="profile only",
                                reason="no kept records for the fish: junction search not run"))
        comp = [f for f in tile_counts if (f, x.target) not in flagged and f in set(states["sample"][states.target == x.target])]
        cnt = np.asarray(tile_counts[x.sample])[w.index.to_numpy()]
        cd = control_depth[x.sample]
        for contig, wc in w.groupby("contig", sort=False):
            t = T[(T.target == x.target) & (T.contig == contig)]
            c = cnt[np.isin(w.index.to_numpy(), wc.index.to_numpy())]
            sel = np.isin(w.index.to_numpy(), wc.index.to_numpy())
            inf = informative_tiles(wc, [np.asarray(tile_counts[f])[w.index.to_numpy()][sel] for f in comp], t)
            p = tile_profile(wc, c, t, cd, informative=inf)
            r = not_covered_runs(p, wc, c, min_tiles, k)
            iv = not_covered_intervals(p, wc, c, min_tiles, max_covered_share, k,
                                       comparison_counts=[np.asarray(tile_counts[f])[w.index.to_numpy()][sel] for f in comp])
            p.insert(0, "sample", x.sample)
            prof.append(p)
            if len(r):
                runs_all.append(r.assign(sample=x.sample, target=x.target))
            if len(iv):
                ti0 = (target_intervals or {}).get((x.target, contig)) or [(int(a_), int(b_)) for a_, b_ in
                                                                            plan["spans"].query("target == @x.target and contig == @contig")[["target_start0", "target_end"]].to_numpy()]
                at = runs_at_target(iv, ti0)
                ch = chance_intervals(p.drop(columns=["sample"]), [(int(a_), int(b_)) for a_, b_ in zip(at.run_start0, at.run_end)], min_tiles, max_covered_share)
                iv = add_chance_columns(iv, ch)
                iv["at_target"] = iv.index.isin(at.index)
                inside_at = np.zeros(len(wc), bool)
                for a_, b_ in zip(at.run_start0, at.run_end):
                    inside_at |= ((wc.pos0 >= a_) & (wc.pos0 < b_)).to_numpy()
                iv = depth_guard(iv, float(np.asarray(c, float)[~inside_at].mean()) if (~inside_at).any() else 0.0)
                ivs_all.append(iv.assign(sample=x.sample, target=x.target))
                if (iv.interval_state != "FOLLOWED").any():
                    skipped.append(dict(sample=x.sample, target=x.target, result_state=getattr(x, state_col), followed="in part",
                                        reason=f"{int((iv.interval_state != 'FOLLOWED').sum())} interval(s) NOT_DECIDABLE_AT_DEPTH: not given to the junction search"))
                iv = iv[iv.interval_state == "FOLLOWED"]
                s0, e0 = int(t.tile_start0.min()), int(t.tile_end.max())
                seq = core.fetch(str(reference), fai, contig, s0, e0)
                ti = (target_intervals or {}).get((x.target, contig)) or [(int(a), int(b)) for a, b in
                                                                           plan["spans"].query("target == @x.target and contig == @contig")[["target_start0", "target_end"]].to_numpy()]
                j = junction_followup(x.sample, x.target, records.get(x.sample, []), seq, contig, s0, iv, cd, k, in_reference=in_reference, params=params,
                                      target_intervals=ti)
                if j["row"] is not None:
                    jrows.append(j["row"])
                for key, acc in (("words", jwords), ("clusters", clus)):
                    if len(j[key]):
                        acc.append(j[key].assign(sample=x.sample, target=x.target))
        if per_copy is not None:
            pc.append(pd.DataFrame(per_copy(x.sample, x.target)).assign(sample=x.sample, target=x.target))
    cat = lambda xs: pd.concat(xs, ignore_index=True) if xs else pd.DataFrame()
    J = pd.DataFrame(jrows)
    if len(J):          # one row per fish x target: the best candidate
        J = J.sort_values(["junction_criteria_met", "junction_dosage"], ascending=False).drop_duplicates(["sample", "target"]).reset_index(drop=True)
    new = apply_junction_tier(states, J, params, state_col)
    return dict(states=new, profiles=cat(prof), runs=cat(runs_all), intervals=cat(ivs_all), not_followed=pd.DataFrame(skipped), junction=J, junction_words=cat(jwords), clip_clusters=cat(clus), per_copy=cat(pc),
                triggers=tt, cc_report=cc_report(new, pedigree, state_col))
