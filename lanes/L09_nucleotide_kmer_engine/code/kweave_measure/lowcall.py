"""Low-call calibration layer (port of the WL174 steps marked MEASURED, 22 Dec 2026: A1, A3, A4, A5, A7, A8, B1, B1b, B2, B2c, C3, C4, C5
of CALIBRATION_SPEC; WL142 MS25, 28 Dec 2026).

A low call is a declared rule on one target in one sample: share of its words found < found_cut AND mean relative dosage < dosage_cut,
on a readable target. This module does not change the call. It says how often the rule fires without a loss (controls), whether the
words of the copy went down together or in part, whether relatives share the call, and how many clusters would be hit by chance.
'low call' is not 'deletion': no function here assigns a mechanism.

Arrays: targets x samples unless stated. A missing value stays missing (NOT_ASSESSED), never 0 and never low."""
from __future__ import annotations

from math import factorial

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

LOW, F_ONLY, D_ONLY, NOT_LOW, NA = "LOW_CALL", "FOUND_LOW_DOSAGE_NOT", "DOSAGE_LOW_FOUND_NOT", "NOT_LOW", "NOT_ASSESSED"
INSUFFICIENT = "INSUFFICIENT_CALIBRATION_SUPPORT"
RULE = dict(found_cut=0.2, dosage_cut=0.35)


def cp_upper(k, n, alpha=0.05):
    """one-sided Clopper-Pearson upper bound"""
    return float("nan") if n == 0 else (1.0 if k >= n else float(stats.beta.ppf(1 - alpha, k + 1, n - k)))


def bh(p):
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    v = np.isfinite(p)
    pv = p[v]
    if len(pv):
        o = np.argsort(pv)
        r = np.minimum.accumulate((pv[o] * len(pv) / np.arange(1, len(pv) + 1))[::-1])[::-1]
        x = np.empty(len(pv))
        x[o] = np.minimum(r, 1)
        q[v] = x
    return q


# ------------------------------------------------------------------------------------------------ words -> cells and regions
def from_words(word_target, region, gc, counts, expected, n_targets):
    """word counts -> found, dosage (targets x samples; no word = missing) and the marker regions.
    found word: count >= max(1, 0.1 x expected); dosage of a word: count / expected, at most 20. Words sorted by target, region."""
    st = np.flatnonzero(np.r_[True, (word_target[1:] != word_target[:-1]) | (region[1:] != region[:-1])])
    n = np.diff(np.r_[st, len(word_target)]).astype(float)
    rt = np.asarray(word_target)[st]
    hit, dos = (np.zeros((len(st), counts.shape[1])) for _ in range(2))
    for j in range(counts.shape[1]):
        e = expected[j, gc]
        c = counts[:, j].astype(float)
        hit[:, j] = np.add.reduceat((c >= hit_threshold(e)).astype(float), st)
        dos[:, j] = np.add.reduceat(np.minimum(c / e, 20), st)
    hist = np.zeros((len(st), expected.shape[1]))
    np.add.at(hist, (np.repeat(np.arange(len(st)), n.astype(int)), gc), 1)
    nw = np.bincount(rt, weights=n, minlength=n_targets)
    f, d = (np.stack([np.bincount(rt, weights=x[:, j], minlength=n_targets) for j in range(x.shape[1])], 1) for x in (hit, dos))
    with np.errstate(invalid="ignore", divide="ignore"):
        f, d = np.where(nw[:, None] > 0, f / nw[:, None], np.nan), np.where(nw[:, None] > 0, d / nw[:, None], np.nan)
    return f, d, dict(region_target=rt, n=n, hit=hit, dos=dos, gc_hist=hist)


# ------------------------------------------------------------------------------------------------ A0 / A8 states
def states(found, dosage, readable, found_cut=0.2, dosage_cut=0.35):
    """-> (low mask, state array); the two discordant quadrants keep their own state"""
    f, d = np.asarray(found, float), np.asarray(dosage, float)
    ok = np.asarray(readable, bool)[:, None] & np.isfinite(f) & np.isfinite(d)
    with np.errstate(invalid="ignore"):
        lf, ld = f < found_cut, d < dosage_cut
    st = np.where(~ok, NA, np.where(lf & ld, LOW, np.where(lf, F_ONLY, np.where(ld, D_ONLY, NOT_LOW))))
    return ok & lf & ld, st


# ------------------------------------------------------------------------------------------------ A1 / A4 sample checks
def sample_qc(found, dosage, readable, control, samples, target_gc=None, low=None, floor=0.05, fold=3.0, gc_rho=0.3):
    """per sample: recovery of the single-copy control targets, GC residual, low-call burden.
    COVERAGE_PROBLEM: share of control targets with dosage < 0.5 above max(floor, fold x cohort median).
    LOW_BURDEN_OUTLIER: low-call share of the other readable targets above the cohort P95, with normal controls (cause not assigned)."""
    c = np.asarray(control, bool) & np.asarray(readable, bool)
    o = ~np.asarray(control, bool) & np.asarray(readable, bool)
    if c.sum() < 20:
        raise SystemExit(f"low-call sample checks need at least 20 readable control targets, got {int(c.sum())}")
    F, D = found[c], dosage[c]
    half = np.nanmean(np.where(np.isfinite(D), D < 0.5, np.nan), 0)
    thr = max(floor, fold * float(np.nanmedian(half)))
    burden = low[o].sum(0) / max(1, o.sum())
    p95 = np.percentile(burden, 95)
    cov = half > thr
    T = pd.DataFrame(dict(sample=samples, control_targets=int(c.sum()), control_found_median=np.nanmedian(F, 0), control_found_min=np.nanmin(F, 0),
                          control_dosage_median=np.nanmedian(D, 0), control_dosage_p05=np.nanpercentile(D, 5, axis=0), control_low_calls=low[c].sum(0),
                          control_share_dosage_below_half=half, coverage_threshold=thr, low_share_other_targets=burden, low_share_p95=p95,
                          COVERAGE_PROBLEM=np.where(cov, "FLAG", "ok"), LOW_BURDEN_OUTLIER=np.where((burden > p95) & (burden > 0) & ~cov, "FLAG", "ok")))
    if target_gc is not None:
        g = np.asarray(target_gc, float)[c]
        rho = np.array([stats.spearmanr(D[:, j], g, nan_policy="omit")[0] for j in range(D.shape[1])])
        T["control_dosage_vs_gc_spearman"] = rho
        T["GC_RESIDUAL"] = np.where(rho > gc_rho, "FLAG", "ok")
    return T


# ------------------------------------------------------------------------------------------------ A3 word misses
CMAX = 60
# the first start is the one of WL174 A3; alone it can stop at a local optimum without a one-haplotype class (planted case, tests)
MIX_STARTS = ([np.log(5), -1.0, 1.0, 0.0], [np.log(20), 0.0, 1.0, 0.2])


def _nb(c, m, r):
    """negative-binomial probability, mean m, size r (closed form: about 20 x faster than stats.nbinom in the fit)"""
    return np.exp(special.gammaln(c + r) - special.gammaln(r) - special.gammaln(np.asarray(c) + 1) + r * np.log(r / (r + m)) + special.xlogy(c, m / (r + m)))


def _nb_sf(k, m, r):
    return special.betainc(k + 1, r, m / (r + m))


def _negll(th, cnt, eg, model):
    cs = np.arange(CMAX + 1)
    if model == "poisson":
        P = stats.poisson.pmf(cs[None, :], eg[:, None])
        P[:, -1] = stats.poisson.sf(CMAX - 1, eg)
    else:
        r = np.exp(th[0])
        if model == "nb":
            P = _nb(cs[None, :], eg[:, None], r)
            P[:, -1] = _nb_sf(CMAX - 1, eg, r)
        else:                                                  # absent (0) + one haplotype (half) + both haplotypes
            a = np.exp(np.r_[0, th[1], th[2]])
            w = a / a.sum()
            k = np.exp(th[3])
            P = np.zeros((len(eg), CMAX + 1))
            for wi, f in ((w[1], 0.5), (w[2], 1.0)):
                m = k * f * eg
                P += wi * _nb(cs[None, :], m[:, None], r)
                P[:, -1] += wi * _nb_sf(CMAX - 1, m, r) - wi * _nb(CMAX, m, r)
            P[:, 0] += w[0]
    return -(cnt * np.log(np.maximum(P, 1e-300))).sum()


def hit_threshold(e):
    """count from which a word is 'found' (rule: count >= max(1, 0.1 x expected count))"""
    return np.maximum(1, 0.1 * np.asarray(e, float))


def word_miss(counts, gc, samples, min_class=500, steep=0.04, size=None):
    """control words x samples counts -> (per sample table, expected count per sample x GC number, miss probability of a present word
    on both / on one haplotype per sample x GC number). GC classes with fewer than min_class words are clipped to the nearest class.
    Three-part mixture per sample: absent word, word on one haplotype (half the count), word on both; common negative-binomial size."""
    C = np.asarray(counts)
    gc = np.asarray(gc, int)
    n = np.bincount(gc, minlength=size or 0)
    big = np.flatnonzero(n >= min_class)
    if not len(big):
        raise SystemExit(f"word-miss model: no GC class with at least {min_class} control words (--min-class)")
    lo, hi = big.min(), big.max()
    cc = np.clip(gc, lo, hi)
    G = np.arange(lo, hi + 1)
    nG = np.array([(cc == g).sum() for g in G])
    nz = nG > 0
    G, nG = G[nz], nG[nz]
    E, M2, M1 = (np.full((C.shape[1], len(n)), np.nan) for _ in range(3))
    rows = []
    for j, s in enumerate(samples):
        c = C[:, j].astype(float)
        eg = np.array([c[cc == g].mean() for g in G])
        if (eg <= 0).any():
            rows.append(dict(sample=s, n_control_words=len(c), control_mean=c.mean(), state="NOT_ASSESSED {a GC class without any count}"))
            continue
        E[j] = np.interp(np.arange(len(n)), G, eg)             # outside the classes: nearest class
        ci = np.minimum(c, CMAX).astype(int)
        cnt = np.array([np.bincount(ci[cc == g], minlength=CMAX + 1) for g in G], float)
        fits = {"poisson": (_negll(None, cnt, eg, "poisson"), 0)}
        o = optimize.minimize(_negll, [np.log(5)], args=(cnt, eg, "nb"), method="Nelder-Mead")
        fits["nb"] = (o.fun, 1)
        o3s = [optimize.minimize(_negll, s, args=(cnt, eg, "mix3"), method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-5, fatol=1e-3)) for s in MIX_STARTS]
        o3 = min(o3s, key=lambda x: x.fun)
        fits["mix3"] = (o3.fun, 4)
        a = np.exp(np.r_[0, o3.x[1], o3.x[2]])
        w = a / a.sum()
        r, k = np.exp(o3.x[0]), np.exp(o3.x[3])
        thr = np.ceil(hit_threshold(eg)) - 1
        M2[j, G] = stats.nbinom.cdf(thr, r, r / (r + k * eg))
        M1[j, G] = stats.nbinom.cdf(thr, r, r / (r + k * eg / 2))
        wt = nG / nG.sum()
        all_ = np.array([n[g] if lo < g < hi else (cc == g).sum() for g in G], float)
        slope = np.polyfit(G, np.log(eg / c.mean()), 1, w=np.sqrt(all_))[0] if len(G) > 1 else np.nan
        rows.append(dict(sample=s, n_control_words=len(c), control_mean=c.mean(), zero_share_observed=(c == 0).mean(), nb_size=float(np.exp(o.x[0])),
                         absent_word_share=w[0], one_haplotype_share=w[1], both_haplotypes_share=w[2], mix_size=r, mix_k=k,
                         miss_present_both=float((wt * M2[j, G]).sum()), miss_present_one=float((wt * M1[j, G]).sum()), gc_slope_log_relative_depth=slope,
                         mix_loglik_gain_over_first_start=float(o3s[0].fun - o3.fun),
                         GC_CURVE_STEEP="FLAG" if slope > steep else "ok", state="ESTIMATED", **{"AIC_" + m: 2 * v + 2 * p for m, (v, p) in fits.items()}))
    T = pd.DataFrame(rows)
    if "absent_word_share" in T:
        v = T.absent_word_share
        mad = np.nanmedian(np.abs(v - np.nanmedian(v)))
        T["ABSENT_SHARE_OUTLIER"] = np.where(np.abs(v - np.nanmedian(v)) > 3 * mad, "FLAG", "ok") if mad > 0 else "ok"
    return T, E, M2, M1, (int(lo), int(hi))


# ------------------------------------------------------------------------------------------------ A5 expected low calls
def region_mc(hit, dos, n, pool, rng, found_cut=0.2, dosage_cut=0.35, r_max=40, draws=20000, chunk=5000):
    """probability of a low call for a stable copy of r marker regions: r whole regions of the single-copy controls drawn with
    replacement (regions stay whole: words of a region are not independent). -> (P[r, sample], share of 'dead' control regions)"""
    P = np.zeros((r_max + 1, hit.shape[1]))
    for r in range(1, r_max + 1):
        k = np.zeros(hit.shape[1])
        for _ in range(0, draws, chunk):
            ix = pool[rng.integers(0, len(pool), (chunk, r))]
            N = n[ix].sum(1)[:, None]
            k += ((hit[ix].sum(1) / N < found_cut) & (dos[ix].sum(1) / N < dosage_cut)).sum(0)
        P[r] = k / (int(np.ceil(draws / chunk)) * chunk)
    dead = (hit[pool] / n[pool, None] < found_cut) & (dos[pool] / n[pool, None] < dosage_cut)
    return P, (dead * n[pool, None]).sum(0) / n[pool].sum()


def expected_low(region_target, n, hit, dos, control, rng, n_targets, found_cut=0.2, dosage_cut=0.35, r_max=40, draws=20000):
    """-> (P_low_control_regions [target, sample], regions per target, words per target, effective regions, MC table).
    Above r_max regions: binomial tail of the dead-region share at (1 - found_cut - 0.02) of the regions (WL174 A3)."""
    nreg = np.bincount(region_target, minlength=n_targets)
    nw = np.bincount(region_target, weights=n, minlength=n_targets)
    n2 = np.bincount(region_target, weights=n ** 2, minlength=n_targets)
    pool = np.flatnonzero(np.asarray(control, bool)[region_target])
    if len(pool) < 100:
        raise SystemExit(f"expected low calls: only {len(pool)} control regions (at least 100 needed)")
    P, dead = region_mc(hit, dos, n, pool, rng, found_cut, dosage_cut, r_max, draws)
    out = P[np.minimum(nreg, r_max)]
    big = nreg > r_max
    share = 1 - found_cut - 0.02
    out[big] = stats.binom.sf(np.floor(share * nreg[big])[:, None].astype(int), nreg[big][:, None], dead[None, :])
    out[nreg == 0] = np.nan
    mc = pd.DataFrame(dict(regions=np.arange(1, r_max + 1), P_low_mean=P[1:].mean(1), P_low_max_sample=P[1:].max(1), draws_per_sample=draws))
    return out, nreg, nw, np.where(n2 > 0, nw ** 2 / np.maximum(n2, 1), 0), mc


def sampling_bound(gc_hist, region_target, miss, nw, reff, n_targets, gc_range, found_cut=0.2):
    """upper bound of P(low) from read sampling alone: floor(effective regions) equal blocks, each missed whole with the word-miss
    probability of its GC mix (WL174 A3). miss = samples x GC number. -> (expected share found, bound)"""
    lo, hi = gc_range
    H = np.zeros((n_targets, gc_hist.shape[1]))
    np.add.at(H, region_target, gc_hist)
    H[:, lo] += H[:, :lo].sum(1)
    H[:, hi] += H[:, hi + 1:].sum(1)
    H[:, :lo] = 0
    H[:, hi + 1:] = 0
    f = 1 - H @ np.nan_to_num(miss[:, :H.shape[1]]).T / np.maximum(nw, 1)[:, None]
    rb = np.maximum(np.floor(reff), 1).astype(int)[:, None] * np.ones((1, miss.shape[0]), int)
    return f, stats.binom.sf(np.floor((1 - found_cut) * rb).astype(int), rb, 1 - f)


# ------------------------------------------------------------------------------------------------ A7 threshold report
def pseudo_copies(region_target, n, hit, dos, control, real, target_gc, nw, nreg, rng, reps=5, near=10):
    """pseudo-copies without a loss: for every real target, one of its `near` nearest single-copy controls (GC, log words) gives the
    regions, resampled whole to the real number of regions. -> found, dosage arrays (reps x real, samples)"""
    ci, ri = np.flatnonzero(control), np.flatnonzero(real)
    order = np.argsort(region_target, kind="stable")
    a = np.searchsorted(region_target[order], np.arange(len(nw)))
    b = np.searchsorted(region_target[order], np.arange(len(nw)), side="right")
    ci = ci[(b - a)[ci] > 0]
    m = min(near, len(ci))
    F, D = [], []
    for _ in range(reps):
        for i in ri:
            if nreg[i] == 0:
                continue
            d = np.abs(target_gc[ci] - target_gc[i]) + np.abs(np.log(nw[ci]) - np.log(nw[i]))
            c = ci[np.argsort(d)[:m]][rng.integers(0, m)]
            bl = order[a[c]:b[c]]
            pick = bl[rng.integers(0, len(bl), nreg[i])]
            N = n[pick].sum()
            F.append(hit[pick].sum(0) / N)
            D.append(dos[pick].sum(0) / N)
    return np.array(F), np.array(D)


def thresholds(found, dosage, control, real, Fp, Dp, rule=RULE, found_grid=None, dosage_grid=None):
    """sweep of the two cuts on controls, pseudo-copies and real cells (reported with every run; no pass rule)"""
    fg = np.round(np.arange(.10, .401, .05), 2) if found_grid is None else np.asarray(found_grid, float)
    dg = np.round(np.arange(.25, .501, .05), 2) if dosage_grid is None else np.asarray(dosage_grid, float)
    rows = []
    fin = lambda m: np.isfinite(found[m]) & np.isfinite(dosage[m])
    nc, nr = int(fin(control).sum()), int(fin(real).sum())
    with np.errstate(invalid="ignore"):
        for f in fg:
            for d in dg:
                L = lambda F_, D_: int(((F_ < f) & (D_ < d)).sum())
                kc, kp, kr = L(found[control], dosage[control]), L(Fp, Dp), L(found[real], dosage[real])
                rows.append(dict(found_cut=f, dosage_cut=d, control_cells=nc, control_low=kc, control_rate=kc / nc, control_rate_up95=cp_upper(kc, nc), pseudo_cells=Fp.size,
                                 pseudo_low=kp, pseudo_rate=kp / Fp.size, pseudo_rate_up95=cp_upper(kp, Fp.size), real_cells=nr, real_low=kr,
                                 expected_false_real=kp / Fp.size * nr, declared_rule="yes" if abs(f - rule["found_cut"]) < 1e-9 and abs(d - rule["dosage_cut"]) < 1e-9 else ""))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ B1 region pattern
def _disp(O, X, R):
    la = O.sum(-1, keepdims=True) / np.maximum(X.sum(-1, keepdims=True), 1e-9)
    return (((O - la * X) ** 2) / (la * X + 1)).sum(-1) / max(R - 1, 1)


def pattern_cell(count, c, e, ref, f, region, seed, B=500):
    """one low call against the proportional reduction of its own words.
    count = words of the target in sample f; c, e = words x samples counts and expected counts; ref = samples without a low call at
    the target; region = region index per word (sorted). Null: a reference sample thinned binomially to the level of the call, whole
    regions resampled, reference mean without that sample."""
    d = np.minimum(c / e, 20)
    rb = np.flatnonzero(np.r_[True, region[1:] != region[:-1]])
    R = len(rb)
    rid = np.repeat(np.arange(R), np.diff(np.r_[rb, len(region)]))
    S = d[:, ref].sum(1)
    mu = S / len(ref) * e[:, f]
    O, X = np.bincount(rid, weights=count, minlength=R), np.bincount(rid, weights=mu, minlength=R)
    lam = O.sum() / max(X.sum(), 1e-9)
    q = O / np.maximum(X, 1e-9)
    inf = mu >= 2
    keep = (count >= np.maximum(2, .5 * mu)) & inf
    Tw = keep.sum() / max(inf.sum(), 1)
    zero = (q < .1) & (X >= 5)
    run = np.diff(np.r_[0, zero.astype(int), 0])
    st, en = np.flatnonzero(run == 1), np.flatnonzero(run == -1)
    Tr = _disp(O, X, R)
    o = dict(regions=R, reference_samples=len(ref), level_vs_reference=lam, regions_zero=int(zero.sum()), regions_normal=int((q >= .5).sum()), zero_runs=len(st),
             longest_zero_run=int((en - st).max()) if len(st) else 0, region_dispersion=float(Tr), words_retained=float(Tw), P_region=np.nan, P_word=np.nan)
    if lam >= .02 and R >= 3 and len(ref) >= 2:
        rng = np.random.default_rng(seed)
        gi = rng.choice(ref, B)
        rloo = (S[None, :] - d[:, gi].T) / (len(ref) - 1)
        ct = rng.binomial(c[:, gi].T.astype(np.int64), np.clip(lam * e[:, f][None, :] / e[:, gi].T, 0, 1)).astype(float)
        mub = rloo * e[:, f][None, :]
        parts = [np.add.reduceat(np.asarray(s, float), rb, axis=1) for s in (ct, mub, (ct >= np.maximum(2, .5 * mub)) & (mub >= 2), mub >= 2)]
        ri = rng.integers(0, R, (B, R))
        Ob, Xb, Nr, Ni = (np.take_along_axis(p, ri, 1) for p in parts)
        o["P_region"] = (1 + (_disp(Ob, Xb, R) >= Tr).sum()) / (B + 1)
        o["P_word"] = (1 + (Nr.sum(1) / np.maximum(Ni.sum(1), 1) >= Tw).sum()) / (B + 1)
    return o


def pattern_calls(T, alpha=0.05, min_ref=6, min_regions=3):
    """BH over the tested cells, then the state (first rule that holds)"""
    T = T.copy()
    T["q_region"], T["q_word"] = bh(T.P_region), bh(T.P_word)

    def one(r):
        if r.reference_samples < min_ref:
            return INSUFFICIENT + " {fewer than %d reference samples}" % min_ref
        if r.regions < min_regions:
            return INSUFFICIENT + " {fewer than %d regions}" % min_regions
        if r.q_region < alpha and r.regions_normal >= 1 and r.regions_zero >= 1:
            return "MARKERS_SUBSET_LOST {regions}"
        if r.q_word < alpha:
            return "MARKERS_SUBSET_LOST {scattered words}"
        if r.level_vs_reference < .05:
            return "MARKERS_ALL_ABSENT"
        if r.q_region >= alpha and r.q_word >= alpha:
            return "MARKERS_PROPORTIONAL_REDUCED"
        return "UNRESOLVED_HETEROGENEOUS"
    T["pattern_state"] = [one(r) for r in T.itertuples()]
    return T


def _slices(word_target):
    s = np.flatnonzero(np.r_[True, word_target[1:] != word_target[:-1]])
    return {int(word_target[a]): (a, b) for a, b in zip(s, np.r_[s[1:], len(word_target)])}


def patterns(word_target, region, gc, counts, expected, low, cells=None, seed=20261222, B=500):
    """every low call (or the given (target, sample) index pairs) -> table with target_index, sample_index and the pattern columns"""
    sp = _slices(word_target)
    cells = np.argwhere(low) if cells is None else np.asarray(cells)
    rows, last = [], None
    for i, f in cells[np.lexsort((cells[:, 1], cells[:, 0]))]:
        i, f = int(i), int(f)
        if i not in sp:
            rows.append(dict(target_index=i, sample_index=f, regions=0, reference_samples=int((~low[i]).sum())))
            continue
        if last != i:
            a, b = sp[i]
            c, e, ref, last = counts[a:b].astype(float), expected[:, gc[a:b]].T, np.flatnonzero(~low[i]), i
        if not len(ref):
            rows.append(dict(target_index=i, sample_index=f, regions=len(np.unique(region[a:b])), reference_samples=0))
            continue
        rows.append(dict(target_index=i, sample_index=f, words=b - a, **pattern_cell(c[:, f], c, e, ref, f, region[a:b], [seed, i, f], B)))
    T = pd.DataFrame(rows)
    for k in ("level_vs_reference", "regions_zero", "regions_normal", "P_region", "P_word"):
        if k not in T:
            T[k] = np.nan
    return pattern_calls(T)


def pattern_controls(word_target, region, gc, counts, expected, low, n=200, seed=20261222, B=500, level=0.12, min_ref=21, min_regions=5):
    """planted controls on the user's own counts (samples without a low call). NEG-: all words thinned to `level` (proportional by
    construction). POS+: 80 % of the expected count set to 0, in one block or in scattered regions."""
    rng0 = np.random.default_rng(seed)
    cand = [(a, b, t) for t, (a, b) in _slices(word_target).items() if (~low[t]).sum() >= min_ref and len(np.unique(region[a:b])) >= min_regions]
    if not cand:
        return pd.DataFrame([dict(control="all", pairs=0, state="NOT_ASSESSED {no target with %d reference samples and %d regions}" % (min_ref, min_regions))])
    rows = []
    for _ in range(n):
        a, b, i = cand[rng0.integers(len(cand))]
        c, e, reg = counts[a:b].astype(float), expected[:, gc[a:b]].T, region[a:b]
        nl = np.flatnonzero(~low[i])
        f = int(rng0.choice(nl))
        ref = nl[nl != f]
        rng = np.random.default_rng([seed, i, f])
        rb = np.flatnonzero(np.r_[True, reg[1:] != reg[:-1]])
        R = len(rb)
        rid = np.repeat(np.arange(R), np.diff(np.r_[rb, len(reg)]))
        X = np.bincount(rid, weights=np.minimum(c / e, 20)[:, ref].mean(1) * e[:, f], minlength=R)
        cum = np.cumsum(X) / X.sum()
        s0 = rng.uniform(0, .2)
        blk = (cum > s0) & (cum <= s0 + .8)
        perm = rng.permutation(R)
        sca = np.zeros(R, bool)
        sca[perm[np.cumsum(X[perm]) / X.sum() <= .8]] = True
        for lab, x in (("NEG- proportional reduction to %g" % level, rng.binomial(c[:, f].astype(np.int64), level).astype(float)),
                       ("POS+ contiguous loss of 80 %", np.where(blk[rid], 0, c[:, f])), ("POS+ scattered loss of 80 %", np.where(sca[rid], 0, c[:, f]))):
            rows.append(dict(control=lab, **pattern_cell(x, c, e, ref, f, reg, [seed, i, f, 1], B)))
    D = pd.DataFrame(rows)
    g = D.groupby("control", sort=False)
    S = g.agg(pairs=("P_region", "size"), median_level=("level_vs_reference", "median"), share_P_le_0_05=("P_region", lambda x: (x <= .05).mean()),
              share_P_le_0_01=("P_region", lambda x: (x <= .01).mean())).reset_index()
    S["pass_rule"] = np.where(S.control.str.startswith("NEG"), "share P <= 0.05 at most 0.10", "share P <= 0.01 at least 0.80")
    S["state"] = np.where(np.where(S.control.str.startswith("NEG"), S.share_P_le_0_05 <= .10, S.share_P_le_0_01 >= .80), "pass", "fail")
    return S


# ------------------------------------------------------------------------------------------------ B1b alternative words
def alternative_recovery(low, links, alt_found, alt_dosage, alpha=0.05, found_cut=0.2, dosage_cut=0.35, gain=0.25):
    """are words of an alternative sequence of the target (counterpart copy, other allele) up in the low sample?
    links = {target index: [alternative target indices]}. Score = largest z of the alternative dosage against the samples without a
    low call; P = rank of the score among them. Recovered: P <= alpha, found and dosage of the best alternative at or above the cuts,
    gain over the reference median >= gain. A target without an alternative is NOT_MEASURABLE, not 'not recovered'."""
    rows, cache = [], {}
    for i, f in np.argwhere(low):
        m = links.get(int(i)) or []
        if not len(m):
            rows.append(dict(target_index=i, sample_index=f, alternatives_tested=0, recovery_state="NOT_MEASURABLE {no alternative sequence}"))
            continue
        if i not in cache:
            ref = np.flatnonzero(~low[i])
            X = alt_dosage[m][:, ref]
            mu, sd = X.mean(1), np.maximum(X.std(1), .05)
            cache[i] = (ref, X, mu, sd, ((X - mu[:, None]) / sd[:, None]).max(0) if len(ref) else np.zeros(0))
        ref, X, mu, sd, Sg = cache[i]
        if len(ref) < 6:
            rows.append(dict(target_index=i, sample_index=f, alternatives_tested=len(m), recovery_state=INSUFFICIENT + " {fewer than 6 reference samples}"))
            continue
        z = (alt_dosage[m][:, f] - mu) / sd
        b = int(z.argmax())
        P = (1 + (Sg >= z[b]).sum()) / (len(ref) + 1)
        dd, med, ff = alt_dosage[m[b], f], np.median(X[b]), alt_found[m[b], f]
        ok = P <= alpha and dd >= dosage_cut and ff >= found_cut and dd - med >= gain
        rows.append(dict(target_index=i, sample_index=f, alternatives_tested=len(m), best_alternative_index=m[b], best_dosage=dd, best_dosage_reference_median=med,
                         best_found=ff, P_alternative=P, recovery_state="ALTERNATIVE_WORDS_RECOVERED" if ok else "NOT_RECOVERED"))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ B2 inheritance
MATINGS = {"het_x_het": (.25, .5, .25), "het_x_hom": (.5, .5, 0.), "hom_x_hom": (1., 0., 0.)}


def _multi_p(counts, probs):
    n = sum(counts)

    def pr(c):
        return factorial(n) / np.prod([factorial(x) for x in c]) * np.prod([p ** x for p, x in zip(probs, c)])
    po, tot = pr(counts), 0.
    for a in range(n + 1):
        for b in range(n + 1 - a):
            q = pr((a, b, n - a - b))
            if q <= po * (1 + 1e-9):
                tot += q
    return min(tot, 1.)


def mendel(counts, eps=.05):
    """largest exact multinomial P of the class counts (0, 0.5, 1) over the matings that can give a 0-class child"""
    return max((_multi_p(counts, tuple((1 - eps) * x + eps / 3 for x in p)), m) for m, p in MATINGS.items())


def _fam_index(family):
    """'' = no family declared: the sample is its own family (never pooled with the other undeclared ones)"""
    lab = [f if f else "\0%d" % i for i, f in enumerate(family)]
    u = sorted(set(lab))
    ix = {f: k for k, f in enumerate(u)}
    return np.array([ix[f] for f in lab]), len(u)


def inheritance(low, dosage, family, block=None, seed=20261222, B=2000, min_sibs=3, near_all=0.9, alpha=0.05, _fi=None):
    """per low call: do full sibs share it more than sibs drawn inside the same pedigree block? Two statistics (low sibs, mean sib
    dosage), one-sided, Bonferroni over the two; and a coarse Mendelian check without parents.
    block = pedigree component of each sample (family labels are permuted inside it); None = one block."""
    nF = low.shape[1]
    fi, nfam = _fam_index(family) if _fi is None else _fi
    size = np.bincount(fi, minlength=nfam)
    D = np.nan_to_num(np.asarray(dosage, float))
    nlow = low.sum(1)
    ci, cj = np.argwhere(low).T
    ut, inv = np.unique(ci, return_inverse=True)               # only targets with a low call are needed
    L32, D32 = low[ut].astype(np.float32), D[ut].astype(np.float32)

    def stat(p):
        H = np.eye(nfam, dtype=np.float32)[p]
        k = (L32 @ H)[inv, p[cj]] - 1.0
        return k, ((D32 @ H)[inv, p[cj]] - D[ci, cj]) / np.maximum(size[p[cj]] - 1, 1)
    k0, d0 = stat(fi)
    rng = np.random.default_rng(seed)
    blocks = [np.arange(nF)] if block is None else [np.flatnonzero(np.asarray(block) == c) for c in sorted(set(block))]
    gc_, ld, nk = np.zeros(len(ci)), np.zeros(len(ci)), np.zeros(len(ci))
    for _ in range(B):
        p = fi.copy()
        for ix in blocks:
            p[ix] = fi[rng.permutation(ix)]
        rng.permutation(nF)                                    # the lane also drew a free shuffle here; kept so that P values reproduce
        k, d = stat(p)
        gc_ += k >= k0 - 1e-9
        ld += d <= d0 + 1e-9
        nk += k
    Pc, Pd = (1 + gc_) / (B + 1), (1 + ld) / (B + 1)
    ns = size[fi[cj]] - 1
    share = np.where(ns > 0, k0 / np.maximum(ns, 1), np.nan)
    exp_ = (nlow[ci] - 1) / (nF - 1)
    cls = np.where(D < .35, 0, np.where(D < .65, 1, 2))
    mem = [np.flatnonzero(fi == f) for f in range(nfam)]
    memo, mp, mm = {}, np.zeros(len(ci)), []
    for r, (i, j) in enumerate(zip(ci, cj)):
        key = tuple(int(x) for x in np.bincount(cls[i, mem[fi[j]]], minlength=3))
        if key not in memo:
            memo[key] = mendel(key)
        mp[r] = memo[key][0]
        mm.append(memo[key][1])
    exc = (np.minimum(Pc, Pd) < alpha / 2) & (share > exp_)
    st = np.where(ns < min_sibs, "not testable {fewer than %d sibs}" % min_sibs, np.where(nlow[ci] >= near_all * nF, "not testable {low in >= %g %% of the samples}" % (100 * near_all),
                  np.where(exc & (mp >= .05), "yes", np.where(exc, "no {sib excess, not Mendelian}", "no"))))
    return pd.DataFrame(dict(target_index=ci, sample_index=cj, sibs=ns, sibs_low=k0.astype(int), sib_share_low=share, expected_share=exp_, null_mean_sibs_low=nk / B,
                             sib_mean_dosage=np.where(ns > 0, d0, np.nan), P_count=Pc, P_dosage=Pd, mendel_best_mating=mm, mendel_P=mp, consistent_inheritance=st))


def fake_family_rate(low, dosage, family, block=None, seed=20261222, B=500, reps=5, gate=0.05):
    """NEG-: family labels permuted inside the blocks, then tested like real families. Share of 'yes' among the testable cells.
    With fewer than 1 / gate testable cells one chance 'yes' is already above the gate: the control cannot decide and says NOT_ASSESSED."""
    fi, nf = _fam_index(family)
    blocks = [np.arange(len(fi))] if block is None else [np.flatnonzero(np.asarray(block) == c) for c in sorted(set(block))]
    rows, need = [], int(np.ceil(1 / gate - 1e-9))
    for r in range(reps):
        rng = np.random.default_rng([seed, 9, r])
        p = fi.copy()
        for ix in blocks:
            p[ix] = fi[rng.permutation(ix)]
        t = inheritance(low, dosage, family, block, seed=seed + 1 + r, B=B, _fi=(p, nf)).consistent_inheritance
        n = int((~t.str.startswith("not testable")).sum())
        y = int((t == "yes").sum())
        rows.append(dict(control="NEG- permuted families", replicate=r, testable_cells=n, yes=y, share_yes=y / n if n else np.nan,
                         state="NOT_ASSESSED {%d testable cells, %d needed}" % (n, need) if n < need else ("pass" if y / n <= gate else "fail"), pass_rule="share <= %g" % gate))
    return pd.DataFrame(rows)


def colowness(low, contig, seed=20261222, draws=1000, trades=600):
    """locus or sample? Mean Jaccard overlap of the low samples of a target with those of targets on other sequences, against (A) curveball
    draws that keep the low count of every target and sample (Strona et al. 2014), (B) samples redrawn uniformly.
    P values are per target, not corrected; locus_or_sample reads them at 0.05, so about 5 % of the testable targets carry a pattern label by chance. q = BH over the testable targets. no_shared_sample_pattern_found = neither test is below 0.05: not evidence for an effect of the locus."""
    rows = np.flatnonzero(low.sum(1) > 0)
    L = low[rows].astype(np.float32)
    nr, nF = L.sum(1), low.shape[1]
    c = np.unique(np.asarray(contig)[rows], return_inverse=True)[1]
    other = (c[:, None] != c[None, :]).astype(np.float32)
    no = np.maximum(other.sum(1), 1)

    def mj(M):
        I = M @ M.T
        n = M.sum(1)
        return (I / np.maximum(n[:, None] + n[None, :] - I, 1) * other).sum(1) / no
    J = mj(L)
    base = [set(np.flatnonzero(L[:, j])) for j in range(nF)]
    rng = np.random.default_rng([seed, 3])
    gA, gB = np.zeros(len(rows)), np.zeros(len(rows))
    for _ in range(draws):
        S = [set(x) for x in base]
        for _t in range(trades):
            a, b = rng.choice(nF, 2, replace=False)
            sh = S[a] & S[b]
            ao, bo = list(S[a] - sh), list(S[b] - sh)
            if not ao and not bo:
                continue
            pool = np.array(ao + bo)
            rng.shuffle(pool)
            S[a], S[b] = sh | set(pool[:len(ao)].tolist()), sh | set(pool[len(ao):].tolist())
        M = np.zeros_like(L)
        for j in range(nF):
            if S[j]:
                M[list(S[j]), j] = 1
        gA += mj(M) >= J - 1e-9
        U = rng.random(L.shape).argsort(1).argsort(1)
        gB += mj((U < nr[:, None]).astype(np.float32)) >= J - 1e-9
    PA, PB = (1 + gA) / (draws + 1), (1 + gB) / (draws + 1)
    test = (nr >= 2) & (nr < .9 * nF) & (other.sum(1) > 0)
    st = np.where(~test, "not testable", np.where(PA < .05, "shared_pattern", np.where(PB < .05, "sample_effect", "no_shared_sample_pattern_found")))
    return pd.DataFrame(dict(target_index=rows, low_samples=nr.astype(int), mean_jaccard_other_sequences=J, P_degree_preserving=PA, P_uniform_samples=PB,
                             q_degree_preserving=bh(np.where(test, PA, np.nan)), q_uniform_samples=bh(np.where(test, PB, np.nan)), locus_or_sample=st))


# ------------------------------------------------------------------------------------------------ C3-C5 clusters
def variable(low, near_all=0.9):
    """copies low in at least one and in fewer than near_all of the samples"""
    n = low.sum(1)
    return (n >= 1) & (n < near_all * low.shape[1])


def control_copy_rate(low, group, rng, near_all=0.9, boot=1000):
    """rate at the level of the copy: lows recur in the same copies, so a rate per cell would overstate the evidence.
    -> q, one-sided 95 % bound, bootstrap interval over whole control groups, cells per low copy"""
    v = variable(low, near_all)
    group = np.asarray(group)
    g = [np.flatnonzero(group == x) for x in np.unique(group)]
    bs = [v[np.concatenate([g[k] for k in rng.integers(0, len(g), len(g))])].mean() for _ in range(boot)]
    k, n = int(v.sum()), len(v)
    lc = low.sum(1)
    return dict(groups=len(g), copies=n, copies_variable=k, q_copy=k / n, q_up95=cp_upper(k, n), boot_low=float(np.percentile(bs, 2.5)), boot_high=float(np.percentile(bs, 97.5)),
                low_cells=int(lc.sum()), cells=int(low.size), cells_per_low_copy=float(lc[lc > 0].mean()) if (lc > 0).any() else np.nan)


def size_class(n):
    return str(n) if n <= 3 else ("4-5" if n <= 5 else ("6-9" if n <= 9 else "10+"))


def smd(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    s = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return (a.mean() - b.mean()) / s if s > 0 else (0.0 if a.mean() == b.mean() else np.inf)


def clusters(low, cluster, control_group, q, q_up, words=None, near_all=0.9, min_groups=5, max_smd=0.5, extra_cell_p=None):
    """per cluster: P(at least one variable copy) without any loss = 1 - prod(1 - q) over its readable copies, beside the observed count.
    cluster / control_group: label per target ('' = none). calibration_support is stated per cluster and never replaced by a default."""
    cluster, cg = np.asarray(cluster, object), np.asarray(control_group, object)
    v = variable(low, near_all)
    csize = pd.Series(cg[cg != ""]).value_counts()
    cclass = {g: size_class(n) for g, n in csize.items() if n >= 2}
    size = pd.Series(cluster[cluster != ""]).value_counts()
    tclass = {c: size_class(n) for c, n in size.items()}
    sup = {}
    for k in set(tclass.values()):
        gs = [g for g, x in cclass.items() if x == k]
        why = []
        if len(gs) < min_groups:
            why.append("%d control groups of %s copies, minimum %d" % (len(gs), k, min_groups))
        elif words is not None:
            s = smd(np.log(words[np.isin(cg, gs)]), np.log(words[np.isin(cluster, [c for c, x in tclass.items() if x == k])]))
            if abs(s) > max_smd:
                why.append("controls differ in marker words, SMD %.2f" % s)
        sup[k] = why
    rows = []
    for c in dict.fromkeys(cluster[cluster != ""]):
        ix = np.flatnonzero(cluster == c)
        n = len(ix)
        r = dict(cluster=c, readable_copies=n, size_class=size_class(n), expected_variable_copies=n * q, P_ge1=1 - (1 - q) ** n, P_ge1_up95=1 - (1 - q_up) ** n,
                 observed_low_cells=int(low[ix].sum()), observed_variable_copies=int(v[ix].sum()), observed_positive="yes" if v[ix].any() else "no",
                 calibration_support="supported" if not sup[size_class(n)] else INSUFFICIENT + " {%s}" % "; ".join(sup[size_class(n)]))
        if extra_cell_p is not None:
            p = extra_cell_p[ix]
            r["P_ge1_control_regions"] = float(1 - np.exp(np.log1p(-np.clip(np.nan_to_num(p), 0, 1 - 1e-12)).sum()))
            r["cells_without_control_region_P"] = int(np.isnan(p).sum())
        rows.append(r)
    return pd.DataFrame(rows)


def cohort_test(T, family, q, q_up, n_samples, rng, mc=2000):
    """how many clusters would be positive without any loss? Whole families drawn with replacement; per cluster a Bernoulli draw with the
    per-sample share of q. P = share of draws at or above the observed number. Reported for all clusters and for the supported ones."""
    fi, nf = _fam_index(family)
    ix = [np.flatnonzero(fi == k) for k in range(nf)]
    rows = []
    for lab, S in (("all clusters", T), ("clusters with calibration support", T[T.calibration_support == "supported"])):
        obs = int((S.observed_positive == "yes").sum())
        for m, x in (("control copies", q), ("control copies, upper 95 % bound", q_up)):
            cnt = np.zeros(mc, int)
            for b in range(mc):
                k = sum(len(ix[t]) for t in rng.integers(0, nf, nf))
                cnt[b] = (rng.random(len(S)) < 1 - (1 - x) ** (S.readable_copies.values * k / n_samples)).sum()
            rows.append(dict(scope=lab, error_model=m, clusters=len(S), clusters_insufficient=int((T.calibration_support != "supported").sum()), observed_positive=obs,
                             expected_positive=float((1 - (1 - x) ** S.readable_copies.values).sum()), mc_mean=float(cnt.mean()) if len(S) else np.nan,
                             mc_97_5=float(np.percentile(cnt, 97.5)), mc_max=int(cnt.max()), P_at_least_observed=(1 + int((cnt >= obs).sum())) / (mc + 1), draws=mc))
    return pd.DataFrame(rows)


def pseudo_clusters(low, control_group, sizes, rng, draws=1000, near_all=0.9):
    """size-matched null: every cluster replaced by as many control copies, drawn as whole control groups until the size is reached"""
    cg = np.asarray(control_group, object)
    v = variable(low, near_all)
    g = [np.flatnonzero(cg == x) for x in np.unique(cg[cg != ""].astype(str))]
    out = np.zeros(draws, int)
    for b in range(draws):
        for n in sizes:
            got = []
            while len(got) < n:
                got.extend(rng.permutation(g[rng.integers(len(g))]).tolist())
            out[b] += v[got[:n]].any()
    return dict(clusters=len(sizes), draws=draws, positive_mean=float(out.mean()), positive_97_5=float(np.percentile(out, 97.5)), positive_max=int(out.max()))
