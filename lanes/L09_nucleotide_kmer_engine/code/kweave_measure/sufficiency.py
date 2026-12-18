"""Sampling sufficiency: repeated nested subsampling, accumulation curves, estimator stabilization, sampling designs and
contrast stability. Every threshold comes from a configuration dict (frozen file of the bench); nothing is hard-wired.

Published frameworks used (not re-derived):
    * sample-based rarefaction, analytic expectation: Colwell et al. 2012, J Plant Ecol 5:3 (doi 10.1093/jpe/rtr044);
    * Chao2 incidence-based richness (bias-corrected form): Chao 1987, Biometrics 43:783;
    * sample coverage of incidence data and coverage-based comparison: Chao & Jost 2012, Ecology 93:2533
      (doi 10.1890/11-1952.1); extrapolation of incidence data: Chao et al. 2014, Ecol Monogr 84:45 (doi 10.1890/13-0133.1),
      as implemented in iNEXT (Hsieh, Ma & Chao 2016, doi 10.1111/2041-210X.12613; R, not installed here - formulas coded
      below and tested against hand-computed cases).
These estimators assume the sampling units (fish) are independent draws. Fish of one full-sib family are not: every
MODEL_EXTRAPOLATION value carries that caveat, and the family designs exist for that reason.

Status vocabulary (one per result):
    EMPIRICALLY_STABILIZED  the criteria hold over >= k successive sample-size increments up to the largest observed size
    MODEL_EXTRAPOLATION     not shown empirically; a model (Chao2 extrapolation, or 1/sqrt(n) interval width) places the
                            requirement between the testable range and extrapolation_factor x the observed size
    INSUFFICIENT_SAMPLING   neither: the answer is 'more than the observed number'
    NON_IDENTIFIABLE        the object or the contrast cannot be measured or estimated with these data at all
Agreement of a subsample with the full observed cohort is INTERNAL REPRODUCIBILITY, not recovery of the population.

SUPERSEDED (phase A.1): the status functions discovery(), value_stabilization(), contrast_stability() and contrast_status()
judge nested subsamples against the full cohort, which is tautological near the full sample, and contrast_status() can
call noise EMPIRICALLY_STABILIZED (verify-defeat F1, F2, F5). They are kept to reproduce phase A and for the descriptive
accumulation rows; judgements come from kweave03.sufficiency2. chao2() here is the bias-corrected form in every case.
"""
from __future__ import annotations

import hashlib
import itertools
import math

import numpy as np
from scipy.stats import t as _t

STATUS = ("EMPIRICALLY_STABILIZED", "MODEL_EXTRAPOLATION", "INSUFFICIENT_SAMPLING", "NON_IDENTIFIABLE")
REPRO_NOTE = "agreement with the full observed cohort = internal reproducibility, not population recovery"


# ---------------------------------------------------------------------------------------------- seeds and orders
def seed_for(base, *key):
    """(numpy seed list, key string, 16-hex digest). The generator of a result depends on its own key only."""
    ks = "|".join(str(k) for k in key)
    h = int.from_bytes(hashlib.sha256(ks.encode("utf-8")).digest()[:8], "big")
    return [int(base), h], ks, f"{h:016x}"


def rng_for(base, *key):
    s, ks, hx = seed_for(base, *key)
    return np.random.default_rng(s), ks, hx


def fish_set_key(fish_ids):
    return hashlib.sha256(";".join(sorted(fish_ids)).encode("utf-8")).hexdigest()[:12]


def nested_orders(rng, n, R):
    """R random orders of n units; the first m entries of an order are a nested subsample of size m."""
    return np.argsort(rng.random((R, n)), axis=1)


def all_orders(n):
    return np.array(list(itertools.permutations(range(n))), dtype=np.int64)


def first_sustained(ok, k_succ):
    """Index i such that ok[i:] is all True and len(ok) - i >= k_succ (criteria met over >= k successive increments up to
    the largest size); the smallest such i. None when there is none. The first crossing alone never counts."""
    ok = np.asarray(ok, bool)
    n = len(ok)
    i = n
    while i > 0 and ok[i - 1]:
        i -= 1
    if i == n or n - i < k_succ:
        return None
    return i


# ---------------------------------------------------------------------------------------------- discovery
def rarefaction_expected(Y, N):
    """Analytic sample-based rarefaction: E[S(n)], n = 0..N, for incidence counts Y (number of units with each item)."""
    Y = np.asarray(Y, int)
    out = np.zeros(N + 1)
    for n in range(1, N + 1):
        cn = math.comb(N, n)
        out[n] = sum(1.0 - math.comb(N - int(y), n) / cn for y in Y)
    return out


def chao2(Y, N):
    """Chao2 (bias-corrected) and the sample coverage of incidence data. Y = incidence counts of the observed items."""
    Y = np.asarray(Y, int)
    Y = Y[Y > 0]
    S = int(len(Y))
    Q1 = int((Y == 1).sum())
    Q2 = int((Y == 2).sum())
    U = int(Y.sum())
    k = (N - 1) / N if N > 0 else 0.0
    Q0 = k * Q1 * (Q1 - 1) / (2.0 * (Q2 + 1))
    if U == 0:
        cov = float("nan")
    elif Q1 == 0:
        cov = 1.0
    elif Q2 > 0:
        cov = 1.0 - (Q1 / U) * ((N - 1) * Q1 / ((N - 1) * Q1 + 2.0 * Q2))
    else:
        cov = 1.0 - (Q1 / U) * ((N - 1) * (Q1 - 1) / ((N - 1) * (Q1 - 1) + 2.0))
    return dict(S_obs=S, Q1=Q1, Q2=Q2, U=U, Q0_hat=float(Q0), S_chao2=float(S + Q0), coverage=float(cov))


def chao2_extrapolate(c, N, m):
    """Expected number of items in N + m units (Colwell et al. 2012 eq. 18; Chao et al. 2014)."""
    S, Q0, Q1 = c["S_obs"], c["Q0_hat"], c["Q1"]
    if Q0 <= 0 or Q1 == 0:
        return float(S)
    return float(S + Q0 * (1.0 - (1.0 - Q1 / (N * Q0 + Q1)) ** m))


def accumulation(I, orders):
    """Monte Carlo accumulation along nested orders. I: (N units, S items) bool. Returns S_n, new_n, repeat_n (R, N):
    items known after n units, items first seen at unit n, observations at unit n of items already known."""
    I = np.asarray(I, bool)
    Io = I[orders]
    cum = np.cumsum(Io, axis=1) > 0
    S_n = cum.sum(2)
    prev = np.concatenate([np.zeros((cum.shape[0], 1, cum.shape[2]), bool), cum[:, :-1]], axis=1)
    new_n = (cum & ~prev).sum(2)
    repeat_n = Io.sum(2) - new_n
    return S_n, new_n, repeat_n


def discovery(I, orders, cfg, unit_name="fish"):
    """Accumulation curve + status for one item set. I: (N, S) incidence (item observed in the unit).
    Returns (curve rows, summary). 'common' items: observed in >= common_min_share of the units."""
    I = np.asarray(I, bool)
    N, S0 = I.shape
    Y = I.sum(0)
    keep = Y > 0
    I, Y = I[:, keep], Y[keep]
    S = int(keep.sum())
    k_succ = cfg["k_successive_increments"]
    rate_max = cfg["new_state_rate_max_per_fish"] if unit_name == "fish" else cfg["new_state_rate_max_per_family"]
    summ = dict(n_units=N, unit=unit_name, n_states_observed=S, note=REPRO_NOTE)
    if N < 2 or S == 0:
        summ.update(status="NON_IDENTIFIABLE", minimum_units="", minimum_units_text="not estimable",
                    reason="no decided state in any unit" if S == 0 else "fewer than 2 units")
        return [], summ
    common = Y >= max(1, math.ceil(cfg["common_min_share"] * N - 1e-9))
    c2 = chao2(Y, N)
    exp_all = rarefaction_expected(Y, N)
    exp_com = rarefaction_expected(Y[common], N) if common.any() else np.zeros(N + 1)
    n_com = int(common.sum())
    S_n, new_n, rep_n = accumulation(I, orders)
    rows = []
    ok = np.zeros(N, bool)
    for n in range(1, N + 1):
        rec_com = exp_com[n] / n_com if n_com else float("nan")
        new_rate = exp_all[n] - exp_all[n - 1]
        ok[n - 1] = (n_com == 0 or rec_com >= cfg["recovery_common_min"]) and new_rate <= rate_max
        rows.append(dict(
            n_units=n, unit=unit_name, expected_states_analytic=round(exp_all[n], 4),
            states_mean=round(float(S_n[:, n - 1].mean()), 4), states_p2_5=float(np.percentile(S_n[:, n - 1], 2.5)),
            states_p97_5=float(np.percentile(S_n[:, n - 1], 97.5)),
            new_states_at_this_increment_expected=round(new_rate, 4),
            new_states_at_this_increment_mean=round(float(new_n[:, n - 1].mean()), 4),
            repeat_observations_of_known_states_mean=round(float(rep_n[:, n - 1].mean()), 4),
            share_of_cohort_states=round(exp_all[n] / S, 4),
            share_of_common_cohort_states=round(rec_com, 4) if n_com else float("nan"),
            criteria_met_at_n=bool(ok[n - 1])))
    i = first_sustained(ok, k_succ)
    cov_ok = (c2["coverage"] >= cfg["sample_coverage_min"])
    summ.update(n_common_states=n_com, singletons_Q1=c2["Q1"], doubletons_Q2=c2["Q2"], chao2_estimate=round(c2["S_chao2"], 2),
                chao2_unseen_estimate=round(c2["Q0_hat"], 2), sample_coverage_at_N=round(c2["coverage"], 4),
                new_states_per_additional_unit_at_N=round(float(exp_all[N] - exp_all[N - 1]), 4))
    if i is not None and cov_ok:
        summ.update(status="EMPIRICALLY_STABILIZED", minimum_units=i + 1, minimum_units_text=str(i + 1), reason="")
        return rows, summ
    # model: Chao2 extrapolation; units needed so that the expected total reaches recovery_common_min of the Chao2 estimate
    # and the expected gain of one more unit is <= the rate limit
    need = None
    lim = int(cfg["extrapolation_factor"] * N)
    for m in range(0, lim - N + 1):
        tot = chao2_extrapolate(c2, N, m)
        gain = chao2_extrapolate(c2, N, m + 1) - tot
        if tot >= cfg["recovery_common_min"] * c2["S_chao2"] and gain <= rate_max:
            need = N + m
            break
    why = []
    if i is None:
        why.append(f"criteria not met over {k_succ} successive increments up to {N} {unit_name}")
    if not cov_ok:
        why.append(f"sample coverage {c2['coverage']:.3f} below {cfg['sample_coverage_min']}")
    if need is not None and need > N - k_succ + 1:
        summ.update(status="MODEL_EXTRAPOLATION", minimum_units=need, minimum_units_text=f"{need} (Chao2 extrapolation; units assumed independent)",
                    reason="; ".join(why))
    else:
        txt = f"> {N}" if need is None else f"> {N} (model value {need} contradicted by the empirical criteria)"
        if need is None:
            txt = f"> {lim} by the Chao2 extrapolation (beyond {cfg['extrapolation_factor']} x observed); empirically > {N}"
        summ.update(status="INSUFFICIENT_SAMPLING", minimum_units="", minimum_units_text=txt, reason="; ".join(why))
    return rows, summ


# ---------------------------------------------------------------------------------------------- stabilization of a value
def _wilson_half(p, n, z=1.959964):
    den = 1.0 + z * z / n
    return z * np.sqrt(p * (1 - p) / n + z * z / (4.0 * n * n)) / den


def value_stabilization(x, orders, cfg, kind="dosage", unit_name="fish"):
    """Stabilization of a mean over nested subsamples. x: values of the units (finite). kind:
        'dosage'     relative change <= rel tolerance (absolute tolerance when |mean| < low_dosage_cut); t interval of the
                     mean, half-width <= rel target x |mean| (absolute target below the cut)
        'frequency'  x is 0 / 1; absolute change <= frequency tolerance; Wilson half-width <= frequency target
        'unit_frequency' x are per-unit frequencies (e.g. per family); absolute rules, t interval
    Returns (rows per n, summary)."""
    x = np.asarray(x, float)
    N = len(x)
    k_succ = cfg["k_successive_increments"]
    share_min = cfg["share_of_resamples_min"]
    summ = dict(n_units=N, unit=unit_name, kind=kind, note=REPRO_NOTE)
    if N < cfg["min_units_for_estimate"] or not np.isfinite(x).all():
        summ.update(status="NON_IDENTIFIABLE", minimum_units="", minimum_units_text="not estimable",
                    reason=f"fewer than {cfg['min_units_for_estimate']} units with a value")
        return [], summ
    xs = x[orders]
    R = xs.shape[0]
    ns = np.arange(1, N + 1)
    cs = np.cumsum(xs, axis=1)
    m = cs / ns
    css = np.cumsum(xs * xs, axis=1)
    var = np.full_like(m, np.nan)
    var[:, 1:] = np.maximum(css[:, 1:] - ns[1:] * m[:, 1:] ** 2, 0.0) / (ns[1:] - 1)
    sd = np.sqrt(var)
    change = np.full_like(m, np.nan)
    change[:, 1:] = np.abs(m[:, 1:] - m[:, :-1])
    if kind == "dosage":
        low = np.abs(m) < cfg["low_dosage_cut"]
        prev_low = np.zeros_like(low)
        prev_low[:, 1:] = np.abs(m[:, :-1]) < cfg["low_dosage_cut"]
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = change / np.abs(np.concatenate([m[:, :1], m[:, :-1]], axis=1))
        ch_ok = np.where(prev_low, change <= cfg["mean_change_abs_tolerance_low_dosage"], rel <= cfg["mean_change_rel_tolerance"])
        tq = np.concatenate([[np.nan], _t.ppf(0.975, ns[1:] - 1)])
        half = tq * sd / np.sqrt(ns)
        target = np.where(low, cfg["ci_halfwidth_abs_target_low_dosage"], cfg["ci_halfwidth_rel_target"] * np.abs(m))
    elif kind == "frequency":
        ch_ok = change <= cfg["frequency_change_abs_tolerance"]
        half = _wilson_half(m, ns)
        target = np.full_like(m, cfg["frequency_ci_halfwidth_abs_target"])
        rel = change
    else:
        ch_ok = change <= cfg["frequency_change_abs_tolerance"]
        tq = np.concatenate([[np.nan], _t.ppf(0.975, ns[1:] - 1)])
        half = tq * sd / np.sqrt(ns)
        target = np.full_like(m, cfg["frequency_ci_halfwidth_abs_target"])
        rel = change
    ci_ok = half <= target
    full = float(x.mean())
    dev = np.abs(m - full)
    rows, ok = [], np.zeros(N, bool)
    for j, n in enumerate(ns):
        if n >= 2:
            s_ch = float(np.mean(ch_ok[:, j]))
            s_ci = float(np.mean(ci_ok[:, j]))
            ok[j] = s_ch >= share_min and s_ci >= share_min
        else:
            s_ch = s_ci = float("nan")
        rows.append(dict(
            n_units=int(n), unit=unit_name, mean_of_subsample_means=round(float(m[:, j].mean()), 5),
            subsample_mean_p2_5=round(float(np.percentile(m[:, j], 2.5)), 5), subsample_mean_p97_5=round(float(np.percentile(m[:, j], 97.5)), 5),
            change_from_previous_increment_median=round(float(np.nanmedian(change[:, j])), 5) if n >= 2 else float("nan"),
            change_from_previous_increment_p95=round(float(np.nanpercentile(change[:, j], 95)), 5) if n >= 2 else float("nan"),
            relative_change_p95=round(float(np.nanpercentile(rel[:, j], 95)), 5) if n >= 2 and np.isfinite(rel[:, j]).any() else float("nan"),
            share_of_resamples_change_within_tolerance=round(s_ch, 4) if n >= 2 else float("nan"),
            ci_halfwidth_median=round(float(np.nanmedian(half[:, j])), 5) if n >= 2 else float("nan"),
            share_of_resamples_ci_within_target=round(s_ci, 4) if n >= 2 else float("nan"),
            abs_deviation_from_cohort_mean_p95_internal_reproducibility=round(float(np.percentile(dev[:, j], 95)), 5),
            criteria_met_at_n=bool(ok[j]), n_resamples=int(R)))
    # criteria are judged for n >= 2 only
    i = first_sustained(ok[1:], k_succ)
    sdN = float(x.std(ddof=1))
    summ.update(cohort_mean=round(full, 5), cohort_sd=round(sdN, 5),
                ci_halfwidth_at_N=round(float(half[0, -1]), 5), ci_target_at_N=round(float(target[0, -1]), 5))
    if i is not None:
        summ.update(status="EMPIRICALLY_STABILIZED", minimum_units=i + 2, minimum_units_text=str(i + 2), reason="")
        return rows, summ
    # model: smallest n whose interval half-width meets the target, sd and mean taken from the observed units
    lim = int(cfg["extrapolation_factor"] * N)
    tgt = float(target[0, -1])
    need = None
    for n in range(2, lim + 1):
        if kind == "frequency":
            h = float(_wilson_half(full, n))
        else:
            h = float(_t.ppf(0.975, n - 1) * sdN / math.sqrt(n))
        if h <= tgt:
            need = n
            break
    why = f"criteria not met over {k_succ} successive increments up to {N} {unit_name}"
    if need is not None and need > N - k_succ + 1:
        summ.update(status="MODEL_EXTRAPOLATION", minimum_units=need,
                    minimum_units_text=f"{need} (interval-width model, units assumed independent)", reason=why)
    elif need is None:
        summ.update(status="INSUFFICIENT_SAMPLING", minimum_units="",
                    minimum_units_text=f"> {lim} by the interval-width model (beyond {cfg['extrapolation_factor']} x observed); empirically > {N}", reason=why)
    else:
        summ.update(status="INSUFFICIENT_SAMPLING", minimum_units="",
                    minimum_units_text=f"> {N} (interval-width model value {need} contradicted by the empirical criteria)", reason=why)
    return rows, summ


# ---------------------------------------------------------------------------------------------- sampling designs
def _n_choose_sets(sizes, m):
    out = 1
    for s in sizes:
        out *= math.comb(s, m)
    return out


def design_cells(groups_of_fish, design, strata=None):
    """Cells of a balanced design that EXIST in the data. groups_of_fish: {group: [fish index...]} (families or components).
    design 'balanced': cells (g groups, m units per group) with >= g groups of size >= m.
    design 'within_group_strata': strata = {group: {stratum: [fish index]}}; cells (g groups, m per stratum) over groups
    with >= 2 strata of size >= m (only those strata are used). Returns list of dict."""
    cells = []
    if design == "balanced":
        sizes = {g: len(v) for g, v in groups_of_fish.items()}
        for m in range(1, max(sizes.values()) + 1):
            feas = [g for g, s in sizes.items() if s >= m]
            for g in range(1, len(feas) + 1):
                nd = sum(_n_choose_sets([sizes[x] for x in comb], m) for comb in itertools.combinations(feas, g))
                cells.append(dict(n_groups=g, units_per_group=m, n_units_total=g * m, feasible_groups=feas, n_distinct_samples=nd))
    else:
        mmax = max((len(v) for s in strata.values() for v in s.values()), default=0)
        for m in range(1, mmax + 1):
            feas = {g: [k for k, v in s.items() if len(v) >= m] for g, s in strata.items()}
            feas = {g: ks for g, ks in feas.items() if len(ks) >= 2}
            for g in range(1, len(feas) + 1):
                nd = sum(math.prod(_n_choose_sets([len(strata[x][k]) for k in feas[x]], m) for x in comb)
                         for comb in itertools.combinations(sorted(feas), g))
                cells.append(dict(n_groups=g, units_per_group=m, n_units_total=sum(sorted((len(feas[x]) * m for x in feas))[:g]),
                                  feasible_groups=sorted(feas), feasible_strata=feas, n_distinct_samples=nd))
    return cells


def draw_cell(rng, cell, groups_of_fish, strata=None):
    """One sample (array of fish indices) of a design cell."""
    gs = list(cell["feasible_groups"])
    pick = [gs[i] for i in rng.choice(len(gs), size=cell["n_groups"], replace=False)]
    idx = []
    for g in pick:
        if strata is None:
            idx.extend(rng.choice(groups_of_fish[g], size=cell["units_per_group"], replace=False).tolist())
        else:
            for k in cell["feasible_strata"][g]:
                idx.extend(rng.choice(strata[g][k], size=cell["units_per_group"], replace=False).tolist())
    return np.array(idx, dtype=np.int64)


def cell_metrics(samples, X, ref, cfg, incidence=None, common=None):
    """Metrics of one design cell for every object column of X (fish x objects, NaN allowed) from a list of samples.
    ref: reference value per object (the full-cohort estimator of the same design). incidence: optional dict
    {discovery object: (I fish x items, common mask)} -> recovery of the cohort's common states."""
    means = np.array([np.nanmean(X[s], axis=0) if np.isfinite(X[s]).any() else np.full(X.shape[1], np.nan) for s in samples])
    dev = np.abs(means - ref)
    low = np.abs(ref) < cfg["low_dosage_cut"]
    tol = np.where(low, cfg["mean_change_abs_tolerance_low_dosage"], cfg["mean_change_rel_tolerance"] * np.abs(ref))
    out = dict(mean=np.nanmean(means, 0), p2_5=np.nanpercentile(means, 2.5, axis=0), p97_5=np.nanpercentile(means, 97.5, axis=0),
               dev_p95=np.nanpercentile(dev, 95, axis=0), share_within_tolerance=np.nanmean(dev <= tol, axis=0))
    disc = {}
    if incidence:
        for k, (I, com) in incidence.items():
            seen = np.array([I[s].any(0) for s in samples])
            ncom = max(int(com.sum()), 1)
            disc[k] = dict(states_mean=float(seen.sum(1).mean()), recovery_common_mean=float((seen[:, com].sum(1) / ncom).mean()),
                           recovery_common_p5=float(np.percentile(seen[:, com].sum(1) / ncom, 5)),
                           share_of_samples_recovery_ok=float(np.mean(seen[:, com].sum(1) / ncom >= cfg["recovery_common_min"])))
    return out, disc


# ---------------------------------------------------------------------------------------------- contrasts
def slope_weighted(W, Y, g, fam):
    """Within-family (family-centred) slope of Y on g for each weight row. W: (R, n) non-negative weights (0 / 1 subsample
    masks, bootstrap counts); Y: (n, O) complete; g: (n,) group code (0 / 1, or 0 / 1 / 2 arrangement dose); fam: (n,)
    integer family codes. Returns (slopes (R, O), sum of squares of the centred g (R,), informative families (R,)).
    A family in which the weighted g does not vary contributes nothing; a row without any varying family gives NaN."""
    W = np.asarray(W, float)
    Y = np.asarray(Y, float)
    g = np.asarray(g, float)
    num = (W * g) @ Y
    ssg = (W * g * g).sum(1)
    ninf = np.zeros(W.shape[0], int)
    for f in np.unique(fam):
        Wf = W * (fam == f)
        nf = Wf.sum(1)
        sg = (Wf * g).sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(nf > 0, sg / nf, 0.0)
        num -= r[:, None] * (Wf @ Y)
        ssg -= r * sg
        ninf += ((Wf * g * g).sum(1) - r * sg) > 1e-12
    with np.errstate(divide="ignore", invalid="ignore"):
        b = np.where(ssg[:, None] > 1e-12, num / ssg[:, None], np.nan)
    return b, ssg, ninf


def contrast_stability(Y, g, fam, rng, cfg):
    """Stability of a within-family contrast for each object column of Y (complete columns only).
    Returns (per-object summary dict of arrays, per-n rows (list of dict of arrays)). Units: fish of the informative
    families (families in which g varies). Steps: full estimate; family-stratified bootstrap interval; nested subsamples
    of the informative fish (direction consistency and change per increment); leave-one-family-out."""
    Y = np.asarray(Y, float)
    g = np.asarray(g, float)
    fam = np.asarray(fam)
    n, O = Y.shape
    inf_f = [f for f in np.unique(fam) if np.ptp(g[fam == f]) > 0]
    inf = np.isin(fam, inf_f)
    res = dict(n_informative_families=len(inf_f), n_informative_fish=int(inf.sum()),
               informative_families=";".join(str(f) for f in inf_f),
               min_cell_size=min((int(min((g[fam == f] == v).sum() for v in np.unique(g[fam == f]))) for f in inf_f), default=0))
    if len(inf_f) == 0:
        return res, []
    Yi, gi, fi = Y[inf], g[inf], fam[inf]
    ni = len(gi)
    b0, _, _ = slope_weighted(np.ones((1, ni)), Yi, gi, fi)
    b0 = b0[0]
    res["effect"] = b0
    # bootstrap within family
    B = cfg["contrast_bootstrap_resamples"]
    Wb = np.zeros((B, ni))
    for f in inf_f:
        ix = np.where(fi == f)[0]
        draw = rng.integers(0, len(ix), size=(B, len(ix)))
        for j in range(len(ix)):
            np.add.at(Wb, (np.arange(B), ix[draw[:, j]]), 1.0)
    bb, _, _ = slope_weighted(Wb, Yi, gi, fi)
    res["boot_lo"] = np.nanpercentile(bb, 2.5, axis=0)
    res["boot_hi"] = np.nanpercentile(bb, 97.5, axis=0)
    res["boot_share_identifiable"] = float(np.isfinite(bb[:, 0]).mean()) if O else float("nan")
    sgn = np.sign(b0)
    with np.errstate(invalid="ignore"):
        res["boot_direction_consistency"] = np.nanmean(np.sign(bb) == sgn, axis=0)
    # leave one family out
    lofo = []
    for f in inf_f:
        w = (fi != f).astype(float)[None, :]
        bf, _, k = slope_weighted(w, Yi, gi, fi)
        lofo.append(bf[0])
    lofo = np.array(lofo)
    res["family_drop_effects"] = lofo
    with np.errstate(invalid="ignore"):
        res["family_drop_sign_flip"] = np.nansum((np.sign(lofo) != sgn) & np.isfinite(lofo), axis=0) > 0
        res["family_drop_max_abs_change"] = np.nanmax(np.abs(lofo - b0), axis=0) if len(inf_f) > 1 else np.full(O, np.nan)
    res["family_drop_n_estimable"] = np.isfinite(lofo).sum(0)
    # nested subsamples of the informative fish
    R = cfg["contrast_nested_resamples"]
    orders = nested_orders(rng, ni, R)
    rank = np.argsort(orders, axis=1)          # rank[r, fish] = position of the fish in order r
    rows, prev = [], None
    for m in range(2, ni + 1):
        W = (rank < m).astype(float)
        bm, _, k = slope_weighted(W, Yi, gi, fi)
        ident = np.isfinite(bm[:, 0]) if O else np.zeros(R, bool)
        with np.errstate(invalid="ignore"):
            dirc = np.nanmean(np.where(np.isfinite(bm), np.sign(bm) == sgn, np.nan), axis=0) if ident.any() else np.full(O, np.nan)
            chg = np.nanpercentile(np.abs(bm - prev), 95, axis=0) if prev is not None and np.isfinite(bm - prev).any() else np.full(O, np.nan)
            within = np.nanmean(np.where(np.isfinite(bm), np.abs(bm - b0) <= cfg["effect_tolerance_abs"], np.nan), axis=0) if ident.any() else np.full(O, np.nan)
        rows.append(dict(n_fish=m, share_identifiable=float(ident.mean()), direction_consistency=dirc, change_p95=chg,
                         share_within_tolerance_of_full=within,
                         effect_mean=np.nanmean(bm, axis=0) if ident.any() else np.full(O, np.nan)))
        prev = bm
    return res, rows


def contrast_status(eff, lo, hi, dir_boot, flip, drop_max, n_inf_fam, n_inf_fish, rows_obj, cfg):
    """Status of one object's contrast -> (status, minimum fish text, reading).
    rows_obj: list of (n, share_identifiable, direction_consistency, change_p95) over the nested subsamples."""
    tol = cfg["effect_tolerance_abs"]
    k = cfg["k_successive_increments"]
    if n_inf_fam < cfg["contrast_min_informative_families"]:
        return "NON_IDENTIFIABLE", "not estimable", f"fewer than {cfg['contrast_min_informative_families']} families in which the grouping varies"
    if not np.isfinite(eff):
        return "NON_IDENTIFIABLE", "not estimable", "no estimate (object without values in the informative fish)"
    near_zero = np.isfinite(lo) and np.isfinite(hi) and lo >= -tol and hi <= tol
    ok = []
    for (n, ident, dc, ch) in rows_obj:
        a = ident >= cfg["share_of_resamples_min"]
        d = near_zero or (np.isfinite(dc) and dc >= cfg["direction_consistency_min"])
        c = np.isfinite(ch) and ch <= tol
        ok.append(bool(a and d and c))
    i = first_sustained(ok, k)
    drop_bad = bool(flip and not near_zero) or (np.isfinite(drop_max) and drop_max > tol)
    cls = "within tolerance of zero" if near_zero else ("direction consistent" if np.isfinite(dir_boot) and dir_boot >= cfg["direction_consistency_min"] else "direction not consistent")
    if i is not None and not drop_bad:
        return "EMPIRICALLY_STABILIZED", str(rows_obj[i][0]), cls
    why = []
    if i is None:
        why.append(f"criteria not met over {k} successive increments up to {n_inf_fish} informative fish")
    if drop_bad:
        why.append("sensitive to dropping one family")
    # model: interval half-width shrinking as 1 / sqrt(n) until it is <= the effect tolerance
    half = (hi - lo) / 2.0 if np.isfinite(lo) and np.isfinite(hi) else float("nan")
    if np.isfinite(half) and half > 0 and not drop_bad:
        need = int(math.ceil(n_inf_fish * (half / tol) ** 2))
        if n_inf_fish - k + 1 < need <= cfg["extrapolation_factor"] * n_inf_fish:
            return "MODEL_EXTRAPOLATION", f"{need} informative fish (interval-width model, same family structure assumed)", cls + "; " + "; ".join(why)
        if need > cfg["extrapolation_factor"] * n_inf_fish:
            return "INSUFFICIENT_SAMPLING", f"> {int(cfg['extrapolation_factor'] * n_inf_fish)} informative fish by the interval-width model; empirically > {n_inf_fish}", cls + "; " + "; ".join(why)
    return "INSUFFICIENT_SAMPLING", f"> {n_inf_fish} informative fish", cls + "; " + "; ".join(why)
