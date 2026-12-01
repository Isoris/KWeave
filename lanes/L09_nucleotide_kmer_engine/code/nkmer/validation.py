"""Panel validation tools (spec 31 section 4; addendum 1). They describe a panel; they never tune it to a wanted number.

leave_copy_out    for every copy of every multi-copy group: design the group's markers WITHOUT that copy, then ask
                  whether the held-out copy carries them (recall) and whether it carries markers of another group
                  (false assignment). Incidence only, no reads.
panel_size_sweep  dosage / presence calls with only n randomly chosen regions per group, n = 1, 2, 3, ...: what is
                  recovered against what is falsely called, per size (the discriminator of the sweep). Needs a
                  truth table, so it runs on synthetic samples or on a sample with an independent benchmark.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .dosage import estimate_dosage
from .settings import Settings
from .targets import CONTROL_CLASS


def leave_copy_out(cat, level, min_members=2) -> pd.DataFrame:
    a = cat._arrays
    car = cat.carriers
    finest = cat.levels[-1]
    in_bg = dict(zip(cat.target_resolution.target_id, cat.target_resolution.in_background))
    lab = [("" if (t.target_class == CONTROL_CLASS or not in_bg.get(t.target_id, True))
            else (t.level(level) or (t.target_id if level == finest else ""))) for t in car]
    names = sorted(set(lab) - {""})
    gid = np.array([names.index(x) if x else -1 for x in lab])
    clean = cat.markers.status.isin(["ACCEPT", "SHARED"]).to_numpy()
    nM = len(cat.markers)
    ok = gid[a["inc_t"]] >= 0
    m_, t_ = a["inc_m"][ok], a["inc_t"][ok]
    g_ = gid[t_]

    def minmax(mm, gg):
        lo = np.full(nM, np.iinfo(np.int64).max)
        hi = np.full(nM, -1)
        np.minimum.at(lo, mm, gg)
        np.maximum.at(hi, mm, gg)
        return lo, hi

    lo, hi = minmax(m_, g_)
    n_car = np.bincount(m_, minlength=nM)
    # a marker with a carrier that has no group at this level (e.g. a control) cannot be group-specific
    labelled_only = np.bincount(a["inc_m"], minlength=nM) == n_car
    single = clean & labelled_only & (lo == hi) & (hi >= 0)
    n_single = np.bincount(lo[single], minlength=len(names))
    size = np.bincount(gid[gid >= 0], minlength=len(names))
    rows = []
    for j in np.flatnonzero(gid >= 0):
        g = gid[j]
        if size[g] < min_members:
            continue
        mj = m_[t_ == j]
        in_j = np.zeros(nM, bool)
        in_j[mj] = True
        rest = in_j[m_] & (t_ != j)
        lo2, hi2 = minmax(m_[rest], g_[rest])
        other = np.zeros(nM, bool)
        other[m_[rest]] = True
        cand = in_j & clean & labelled_only & other & (lo2 == hi2)
        hits = np.bincount(lo2[cand], minlength=len(names))
        private = int((single & in_j & (n_car == 1)).sum())
        designed = int(n_single[g] - private)
        core_wo = single & (lo == g) & ((n_car - in_j) == size[g] - 1) & ((n_car - in_j) > 0)
        n_core = int(core_wo.sum())
        f = hits.astype(float)
        f[g] = -1
        denom = n_single + hits
        rate = np.where(denom > 0, f / np.maximum(denom, 1), 0.0)
        rate[g] = -1
        h = int(np.argmax(rate)) if len(names) > 1 else -1
        rec_any = hits[g] / designed if designed else np.nan
        rec_core = float((core_wo & in_j).sum() / n_core) if n_core else np.nan
        false_best = float(rate[h]) if h >= 0 and rate[h] > 0 else 0.0
        score = rec_core if n_core else rec_any
        if not np.isfinite(score) or designed == 0:
            call = "no marker designed without this copy"
        elif score == 0 and false_best == 0:
            call = "not recovered: carries no marker of any group designed without it"
        elif score > false_best:
            call = names[g]
        else:
            call = names[h]
        rows.append(dict(level=level, group=names[g], held_out_copy=car[j].target_id, n_other_members=int(size[g] - 1),
                         n_markers_designed=designed, recall_any=round(rec_any, 4) if np.isfinite(rec_any) else np.nan,
                         n_core_designed=n_core, recall_core=round(rec_core, 4) if np.isfinite(rec_core) else np.nan,
                         best_other_group=names[h] if h >= 0 and rate[h] > 0 else "", false_rate_best_other=round(false_best, 4),
                         assigned_to=call, correct=call == names[g]))
    return pd.DataFrame(rows)


def panel_size_sweep(cat, counts, truth, sample="", level=None, sizes=(1, 2, 3, 5, 8, 0), reps=3, seed=1,
                     settings: Settings = None, rel_tol=0.15, abs_tol=0.25) -> pd.DataFrame:
    """truth: {(level, group): expected value}. sizes: number of regions kept per group (0 = all regions).
    Per size: groups evaluated, recovered, falsely called, no call, and the median absolute error.
    Presence rows (finest level): truth > 0 and DETECTED = recovered; truth > 0 and NOT_DETECTED, or truth = 0 and
    DETECTED = falsely called; UNRESOLVED / NOT_COUNTED = no call. Dosage rows: within rel_tol = recovered,
    outside = falsely called (a number was given and it is off); no estimate = no call."""
    S = settings or Settings()
    m = cat.markers
    finest = cat.levels[-1]
    rng = np.random.default_rng(seed)
    base = np.asarray(counts, float)
    out = []
    lv_list = [level] if level else sorted({lv for lv, _g in truth if lv in cat.levels}, key=cat.levels.index)
    for lv in lv_list:
        spec = m[f"specific@{lv}"].to_numpy()
        grp = m[f"group@{lv}"].to_numpy()
        reg = m[f"region@{lv}"].to_numpy()
        groups = [g for (l2, g) in truth if l2 == lv]
        for n in sizes:
            for rep in range(1 if n == 0 else reps):
                c = base.copy()
                for g in groups:
                    sel = np.flatnonzero(spec & (grp == g))
                    regs = np.unique(reg[sel])
                    if n and regs.size > n:
                        keep = set(rng.choice(regs, n, replace=False).tolist())
                        c[sel[~np.isin(reg[sel], list(keep))]] = np.nan
                e = estimate_dosage(cat, c, sample, S, mixture=False).estimates
                e = e[e.level == lv].set_index("group")
                for g in groups:
                    r, v = e.loc[g], truth[(lv, g)]
                    if lv == finest:
                        if r.status == "DETECTED":
                            res = "recovered" if v > 0 else "false_call"
                        elif r.status == "NOT_DETECTED":
                            res = "recovered" if v == 0 else "false_call"
                        else:
                            res = "no_call"
                        err = abs(r.estimate - v) if np.isfinite(r.estimate) else np.nan
                    elif not np.isfinite(r.estimate):
                        res, err = "no_call", np.nan
                    else:
                        err = abs(r.estimate - v)
                        res = "recovered" if err <= (rel_tol * v if v else abs_tol) else "false_call"
                    out.append(dict(level=lv, n_regions_kept="all" if n == 0 else n, rep=rep, group=g, result=res, abs_error=err))
    d = pd.DataFrame(out)
    if d.empty:
        return d
    s = d.groupby(["level", "n_regions_kept"], sort=False).agg(
        n_evaluated=("result", "size"), recovered=("result", lambda x: int((x == "recovered").sum())),
        false_call=("result", lambda x: int((x == "false_call").sum())), no_call=("result", lambda x: int((x == "no_call").sum())),
        median_abs_error=("abs_error", "median")).reset_index()
    s.insert(0, "sample", sample)
    s["recovered_rate"] = (s.recovered / s.n_evaluated).round(3)
    s["false_call_rate"] = (s.false_call / s.n_evaluated).round(3)
    return s


# ------------------------------------------------------------------------------------------------ F-C07b: group-level hold-out

def _group_ids(cat, level):
    car = cat.carriers
    finest = cat.levels[-1]
    in_bg = dict(zip(cat.target_resolution.target_id, cat.target_resolution.in_background)) if len(cat.target_resolution) else {}
    lab = [("" if (t.target_class == CONTROL_CLASS or not in_bg.get(t.target_id, True))
            else (t.level(level) or (t.target_id if level == finest else ""))) for t in car]
    names = sorted(set(lab) - {""})
    idx = {n: i for i, n in enumerate(names)}
    return np.array([idx[x] if x else -1 for x in lab], np.int64), names


def holdout_core(inc_m, inc_t, inc_c, gid, clean, held, n_markers, n_groups):
    """The numeric core of leave_group_out, on raw incidence arrays (rows sorted by marker):
    inc_m / inc_t / inc_c = marker index, target index, occurrences; gid = group index per target (-1 = none);
    clean = bool per marker; held = bool per target (the left-out copies).
    The panel is REBUILT without the held-out copies: a clean word is specific to group g when every remaining carrier
    with a group belongs to g and no carrier is unlabelled; it is a core word when every remaining copy of g carries it
    with one multiplicity q. Returns per-group arrays and per-held-out-copy arrays."""
    lab_ok = np.bincount(inc_m[gid[inc_t] < 0], minlength=n_markers) == 0
    rest = ~held[inc_t] & (gid[inc_t] >= 0)
    m_r, g_r, c_r = inc_m[rest], gid[inc_t[rest]], inc_c[rest]
    lo = np.full(n_markers, n_groups, np.int64)
    hi = np.full(n_markers, -1, np.int64)
    qlo = np.full(n_markers, np.iinfo(np.int64).max, np.int64)
    qhi = np.zeros(n_markers, np.int64)
    ncar = np.bincount(m_r, minlength=n_markers)
    if m_r.size:
        st = np.flatnonzero(np.r_[True, m_r[1:] != m_r[:-1]])
        pm = m_r[st]
        lo[pm], hi[pm] = np.minimum.reduceat(g_r, st), np.maximum.reduceat(g_r, st)
        qlo[pm], qhi[pm] = np.minimum.reduceat(c_r, st), np.maximum.reduceat(c_r, st)
    spec = clean & lab_ok & (lo == hi) & (hi >= 0)
    grp = np.where(spec, lo, -1)
    n_rest = np.bincount(gid[~held & (gid >= 0)], minlength=n_groups)
    core_w = spec & (ncar == n_rest[np.maximum(grp, 0)]) & (qlo == qhi)
    n_spec = np.bincount(grp[spec], minlength=n_groups)
    n_core = np.bincount(grp[core_w], minlength=n_groups)
    # the held-out copies against the rebuilt panel
    hrow = held[inc_t] & (gid[inc_t] >= 0)
    m_h, t_h, c_h = inc_m[hrow], inc_t[hrow], inc_c[hrow]
    gm, gt = grp[m_h], gid[t_h]
    nT = gid.size
    own = (gm == gt)
    own_spec = np.bincount(t_h[own], minlength=nT)
    false_w = np.bincount(t_h[(gm >= 0) & ~own], minlength=nT)
    cw = own & core_w[m_h]
    own_core = np.bincount(t_h[cw], minlength=nT)
    dose = np.bincount(t_h[cw], weights=c_h[cw] / np.maximum(qlo[m_h[cw]], 1), minlength=nT)
    return dict(n_rest=n_rest, n_specific=n_spec, n_core=n_core, own_specific=own_spec, false_words=false_w,
                own_core=own_core, dose_sum=dose)


def leave_group_out(cat, level, holdout_level=None, holdout_sets=None, fraction=None, reps=1, seed=1, max_sets=0,
                    time_budget_s=None, log=None) -> pd.DataFrame:
    """Leave out a GROUP of copies, rebuild the panel of every group at `level` without them, and test the left-out
    copies against the rebuilt panel (reference side, no reads; 5S request R3, spec 31 section 4).

    The left-out sets, one of:
      holdout_level  a level name of the target table (e.g. 'locus' = array, 'lineage', 'species'): every value is
                     one left-out set (max_sets > 0: a random sample of that many, stratified design; the rest is
                     reported as not run)
      holdout_sets   {name: iterable of target ids}
      fraction       a random share of the copies of EVERY group at once (e.g. 0.10), `reps` times
    Per left-out set and group that lost copies: words of the rebuilt panel (specific, core), recall of the left-out
    copies (share of the rebuilt core / specific words each carries; mean and minimum), dosage recovery (sum over
    left-out copies of the mean over core words of occurrences / q, against the number of left-out copies),
    false assignment (words of OTHER groups' rebuilt panels among the marker words a left-out copy carries), and
    the seconds the set took. A group with no remaining copy cannot be rebuilt: its row says so and gives only the
    false assignment of its copies (the leave-lineage-out negative)."""
    import time
    a = cat._arrays
    car = cat.carriers
    gid, names = _group_ids(cat, level)
    G, nM, nT = len(names), len(cat.markers), len(car)
    clean = cat.markers.status.isin(["ACCEPT", "SHARED"]).to_numpy()
    inc_m, inc_t, inc_c = a["inc_m"], a["inc_t"], a["inc_c"]
    ids = [t.target_id for t in car]
    pos = {t: i for i, t in enumerate(ids)}
    sets = {}
    not_run = 0
    rng = np.random.default_rng(seed)
    if holdout_sets is not None:
        for n, members in holdout_sets.items():
            h = np.zeros(nT, bool)
            h[[pos[m] for m in members if m in pos]] = True
            sets[str(n)] = h
    elif holdout_level is not None:
        lab = np.array([t.level(holdout_level) for t in car], dtype=object)
        vals = sorted(set(lab[(gid >= 0) & (lab != "")]))
        if max_sets and len(vals) > max_sets:
            not_run = len(vals) - max_sets
            vals = sorted(rng.choice(np.array(vals, dtype=object), max_sets, replace=False).tolist())
        for v in vals:
            sets[f"{holdout_level}={v}"] = (lab == v) & (gid >= 0)
    elif fraction:
        for r in range(reps):
            h = np.zeros(nT, bool)
            for g in range(G):
                mem = np.flatnonzero(gid == g)
                n = int(round(fraction * mem.size))
                if mem.size >= 2 and n == 0:
                    n = 1
                n = min(n, mem.size - 1)
                if n > 0:
                    h[rng.choice(mem, n, replace=False)] = True
            sets[f"random_{fraction:g}_rep{r + 1}"] = h
    else:
        raise ValueError("give holdout_level, holdout_sets or fraction")
    rows = []
    t_all = time.time()
    done = 0
    for name, held in sets.items():
        if time_budget_s and time.time() - t_all > time_budget_s:
            not_run += len(sets) - done
            break
        t0 = time.time()
        r = holdout_core(inc_m, inc_t, inc_c, gid, clean, held, nM, G)
        sec = time.time() - t0
        done += 1
        hg = gid[held]
        for g in np.unique(hg[hg >= 0]):
            mem = np.flatnonzero(held & (gid == g))
            nc, ns = int(r["n_core"][g]), int(r["n_specific"][g])
            rec_core = r["own_core"][mem] / nc if nc else np.full(mem.size, np.nan)
            rec_any = r["own_specific"][mem] / ns if ns else np.full(mem.size, np.nan)
            dose = r["dose_sum"][mem] / nc if nc else np.full(mem.size, np.nan)
            tot = r["own_specific"][mem] + r["false_words"][mem]
            false_rate = np.where(tot > 0, r["false_words"][mem] / np.maximum(tot, 1), 0.0)
            if r["n_rest"][g] == 0:
                status = "GROUP_FULLY_LEFT_OUT: no panel can be rebuilt; only false assignment is reported"
            elif ns == 0:
                status = "NO_SPECIFIC_WORD_WITHOUT_THE_LEFT_OUT_COPIES"
            elif nc == 0:
                status = "NO_CORE_WORD: recall on specific words only, no dosage recovery"
            else:
                status = "REBUILT"
            rows.append(dict(
                level=level, holdout=name, group=names[g], n_left_out=int(mem.size), n_remaining=int(r["n_rest"][g]),
                n_specific_rebuilt=ns, n_core_rebuilt=nc,
                recall_any_mean=round(float(np.nanmean(rec_any)), 4) if ns else np.nan,
                recall_core_mean=round(float(np.nanmean(rec_core)), 4) if nc else np.nan,
                recall_core_min=round(float(np.nanmin(rec_core)), 4) if nc else np.nan,
                dosage_recovered=round(float(np.nansum(dose)), 4) if nc else np.nan, dosage_truth=int(mem.size),
                dosage_recovery_ratio=round(float(np.nansum(dose) / mem.size), 4) if nc else np.nan,
                false_assignment_mean=round(float(false_rate.mean()), 4), false_assignment_max=round(float(false_rate.max()), 4),
                n_left_out_assigned_elsewhere=int((r["false_words"][mem] > r["own_specific"][mem]).sum()),
                status=status, seconds_per_holdout_set=round(sec, 3)))
        if log:
            log(f"  left out {name}: {int(held.sum()):,} copies, {sec:.2f} s")
    d = pd.DataFrame(rows)
    d.attrs["n_holdout_sets_run"] = done
    d.attrs["n_holdout_sets_not_run"] = int(not_run)
    d.attrs["seconds_total"] = round(time.time() - t_all, 2)
    return d


def leave_lineage_out(cat, level, lineage_level, **kw) -> pd.DataFrame:
    """Leave-lineage-out for HOG / clade panels (spec 31 section 4): every value of `lineage_level` (a column of the
    target table that holds the frozen lineage / clade / species of each copy; groups come from lane L08, the engine
    never derives them) is left out in turn; the panels of the groups at `level` are rebuilt from the other lineages
    and tested on the left-out lineage's copies. A group that exists in one lineage only cannot be rebuilt: its
    copies then test false assignment to the remaining (sister) groups."""
    return leave_group_out(cat, level, holdout_level=lineage_level, **kw)


def holdout_design(n_sets, seconds_per_set, budget_s=1200):
    """Arithmetic for the full design against the 20-minute budget of a statistical step, and the stratified design
    that fits: dict(full_seconds, fits, n_sets_in_budget)."""
    full = n_sets * seconds_per_set
    return dict(n_sets=int(n_sets), seconds_per_set=round(seconds_per_set, 3), full_seconds=round(full, 1),
                fits_budget=bool(full <= budget_s), budget_s=budget_s,
                n_sets_in_budget=int(min(n_sets, budget_s // max(seconds_per_set, 1e-9))),
                design="all sets" if full <= budget_s else
                "stratified: draw the sets at random within strata (group size class x haplotype) up to n_sets_in_budget; "
                "report the sets not run")


def specificity_setting_impact(cat, offtarget_fractions=(0.0, 0.001, 0.01), competitor_fractions=(0.0, 0.001, 0.01),
                               by="target_class") -> pd.DataFrame:
    """How many words of a catalogue each specificity setting keeps (the defaults are open author decisions; this
    table lets a panel be read under each without changing a default). A word is KEPT when it passes the off-target
    rule, the competitor rule, the exclusion lists and, when the filter is on, the low-complexity rejection.
    Rows: per class and per setting = (low-complexity filter on / off) x off-target tolerance x competitor tolerance;
    the row of the catalogue's own settings is marked."""
    m = cat.markers
    S = cat.manifest.get("settings", {})
    if "off_target" not in m or m.off_target.isna().all():
        raise ValueError("the catalogue was not screened against a reference")
    off = m.off_target.to_numpy(float)
    comp = m.competitor_occ.to_numpy(float) if "competitor_occ" in m else np.zeros(len(m))
    on = np.maximum(m.target_occurrences.to_numpy(float), m.ref_in_target.to_numpy(float))
    excl = (m.excluded_by != "").to_numpy()
    lowc = m.quality_flags.str.contains("homopolymer|low_complexity").to_numpy()
    ctrl = m.status.str.startswith("CONTROL").to_numpy()
    keys = m[by].to_numpy()
    rows = []
    cur = (bool(S.get("reject_flags")), float(S.get("offtarget_max_fraction", 0.0)), float(S.get("competitor_max_fraction", 0.0)))
    for filt in (True, False):
        for fo in offtarget_fractions:
            for fc in competitor_fractions:
                keep = ((off <= fo * (on + off)) & (comp <= fc * (on + comp)) & ~excl & ~(lowc & filt)) & ~ctrl
                for kcls in pd.unique(keys):
                    sel = (keys == kcls) & ~ctrl
                    if not sel.any():
                        continue
                    rows.append(dict(**{by: kcls}, low_complexity_filter="on" if filt else "off", offtarget_max_fraction=fo,
                                     competitor_max_fraction=fc, n_candidate_words=int(sel.sum()), n_words_kept=int((keep & sel).sum()),
                                     n_rejected_low_complexity_only=int((sel & lowc & filt & (off <= fo * (on + off)) & (comp <= fc * (on + comp)) & ~excl).sum()),
                                     is_current_setting=(filt, float(fo), float(fc)) == cur,
                                     note="PROPOSAL settings; defaults (filter on, zero tolerance) are open author decisions"))
    return pd.DataFrame(rows)


def region_parity(word_class, full_counts, region_counts, region_unmapped_counts=None, estimator=None,
                  min_recovered=None, max_estimate_change=None, sample="", settings: Settings = None) -> pd.DataFrame:
    """Parity of the region-first read source against the full decode of the SAME fish (same words, same policy).

    word_class    array aligned to the counts (e.g. hairpin / junction / spacer / control)
    *_counts      counts of the same words from the full-decode store, the region store, the region + unmapped store
    estimator     optional callable(counts) -> {estimate name: value}: every estimate is recomputed per read source
    Per class and read source: share of the full-decode count recovered, words with any loss, words with a gain
    (must be 0: a region stream is a subset of the full stream), then per estimate the relative change, and the
    verdict under the PROPOSED criterion (Settings.parity_min_recovered, parity_max_estimate_change; the author
    decides): PASS_PROPOSED_CRITERION / PREVIEW_ONLY."""
    S = settings or Settings()
    mr = S.parity_min_recovered if min_recovered is None else min_recovered
    mc = S.parity_max_estimate_change if max_estimate_change is None else max_estimate_change
    word_class = np.asarray(word_class)
    full = np.asarray(full_counts, float)
    rows = []
    modes = [("regions", region_counts)] + ([("regions+unmapped", region_unmapped_counts)] if region_unmapped_counts is not None else [])
    e_full = estimator(full) if estimator else {}
    for mode, c in modes:
        c = np.asarray(c, float)
        e_mode = estimator(c) if estimator else {}
        for cl in pd.unique(word_class):
            sel = word_class == cl
            sf, sr = float(full[sel].sum()), float(c[sel].sum())
            rows.append(dict(sample=sample, read_source=mode, row_type="word_class", name=cl, n_words=int(sel.sum()),
                             full_decode=sf, region_mode=sr, share_recovered=round(sr / sf, 6) if sf else np.nan,
                             n_words_with_loss=int((c[sel] < full[sel]).sum()), n_words_with_gain=int((c[sel] > full[sel]).sum()),
                             relative_change=round((sr - sf) / sf, 6) if sf else np.nan))
        for name, v in e_full.items():
            r = e_mode.get(name, np.nan)
            rows.append(dict(sample=sample, read_source=mode, row_type="estimate", name=name, n_words=np.nan, full_decode=v,
                             region_mode=r, share_recovered=np.nan, n_words_with_loss=np.nan, n_words_with_gain=np.nan,
                             relative_change=round((r - v) / v, 6) if v else np.nan))
    d = pd.DataFrame(rows)
    verdicts = {}
    for mode, g in d.groupby("read_source"):
        wc = g[g.row_type == "word_class"]
        es = g[g.row_type == "estimate"]
        ok = bool((wc.share_recovered >= mr).all() and (wc.n_words_with_gain == 0).all()
                  and (es.relative_change.abs() < mc).all())
        verdicts[mode] = "PASS_PROPOSED_CRITERION" if ok else "PREVIEW_ONLY (full decode stays the mode of record)"
    d["verdict_proposed_criterion"] = d.read_source.map(verdicts)
    d["criterion"] = f">= {mr:g} of every word-class count recovered and every estimate changes by < {mc:g} (PROPOSAL)"
    return d
