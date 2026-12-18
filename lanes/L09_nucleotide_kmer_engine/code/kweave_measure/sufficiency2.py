"""Sampling sufficiency, phase A.1 rules (after the independent verify-defeat of phase A and the author's decisions).

What changed against kweave03.sufficiency (kept for reproducing phase A; its status functions are SUPERSEDED):
    * Tail safeguard. Nested subsampling without replacement is tautological near the full sample (a subsample of N - 2
      fish compared with the cohort is nearly the cohort). The primary judgement here is a DISJOINT split-sample
      comparison: n units (A) against n other units (B). Informative sizes are n = 2 .. floor(N / 2); the largest
      informative n is reported with every result; sizes above it are never judged.
    * One criterion in the empirical and in the model branch (same rate, same target, same tolerance).
    * A model value <= N is INSUFFICIENT_SAMPLING, never MODEL_EXTRAPOLATION; beyond extrapolation_factor x N the
      answer is INSUFFICIENT_SAMPLING.
    * A range of sufficient sample sizes: bootstrap of the units, minimum n recomputed per replicate.
    * Contrasts: EMPIRICALLY_STABILIZED needs a determined class from the full informative set (bootstrap direction
      >= threshold, or interval within +- tolerance) AND the split criterion; zero within-family variation is
      NON_IDENTIFIABLE; NaN bootstrap replicates are excluded from numerator and denominator; a family drop that
      cannot be estimated counts as sensitive.
    * Chao2 follows the iNEXT rule (classic form when Q2 > 0, bias-corrected when Q2 = 0).
Agreement between two halves of the observed fish is still INTERNAL reproducibility, not recovery of the population.
"""
from __future__ import annotations

import math

import numpy as np

from . import sufficiency as S

STATUS = S.STATUS
REPRO_NOTE = "agreement between disjoint halves of the observed units = internal reproducibility, not population recovery"
Z = 1.959964


def informative_sizes(N):
    """Split sizes at which two disjoint subsamples of n units exist: 2 .. floor(N / 2)."""
    return list(range(2, N // 2 + 1))


def _pct(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if not len(v):
        return float("nan"), float("nan"), float("nan")
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 50)), float(np.percentile(v, 97.5))


def range_summary(mins, n_boot):
    """mins: minimum sufficient n per bootstrap replicate (None when the replicate does not stabilize)."""
    ok = [m for m in mins if m is not None]
    lo, md, hi = _pct(ok)
    share = len(ok) / n_boot if n_boot else float("nan")
    txt = (f"{lo:.0f}-{hi:.0f} (median {md:.0f}) in {len(ok)} of {n_boot} bootstrap replicates; the other {n_boot - len(ok)} do not reach stabilization"
           if ok else f"no bootstrap replicate reaches stabilization (0 of {n_boot})")
    return dict(bootstrap_replicates=n_boot, bootstrap_share_stabilized=round(share, 4), minimum_n_boot_p2_5=lo, minimum_n_boot_median=md,
                minimum_n_boot_p97_5=hi, sufficient_n_range_text=txt)


def model_status(need, N, n_inf, factor, what):
    """Status from a model value alone (the empirical criteria were not sustained)."""
    lim = int(factor * N)
    if need is None:
        return "INSUFFICIENT_SAMPLING", f"> {lim} by the {what} (beyond {factor} x observed = insufficient empirical support); empirically > {n_inf} per disjoint half"
    if need <= n_inf:
        return "INSUFFICIENT_SAMPLING", f"> {n_inf} per disjoint half (model value {need} contradicted by the empirical criteria)"
    if need <= N:
        return "INSUFFICIENT_SAMPLING", f"> {n_inf} per disjoint half (model value {need} lies inside the observed sample but above the largest informative split size {n_inf}: not empirically supported)"
    return "MODEL_EXTRAPOLATION", f"{need} ({what}; units assumed independent; not shown empirically)"


# ---------------------------------------------------------------------------------------------- Chao2, coverage, rate
def chao2_inext(Y, N):
    """Chao2 with the iNEXT rule. Keeps the always-bias-corrected value of phase A in S_chao2_bias_corrected."""
    c = S.chao2(Y, N)
    k = (N - 1) / N if N > 0 else 0.0
    Q1, Q2 = c["Q1"], c["Q2"]
    if Q2 > 0:
        q0, form = k * Q1 * Q1 / (2.0 * Q2), "classic (Q2 > 0)"
    else:
        q0, form = k * Q1 * (Q1 - 1) / 2.0, "bias-corrected (Q2 = 0)"
    out = dict(c)
    out.update(S_chao2_bias_corrected=c["S_chao2"], Q0_bias_corrected=c["Q0_hat"], Q0_hat=float(q0), S_chao2=float(c["S_obs"] + q0), chao2_form=form)
    return out


def coverage_at(Y, N, n):
    """Estimated sample coverage of incidence data at n units: Chao & Jost 2012 interpolation (n < N), Chao et al. 2014
    extrapolation (n >= N)."""
    Y = np.asarray(Y, int)
    Y = Y[Y > 0]
    U = int(Y.sum())
    if U == 0:
        return float("nan")
    Q1, Q2 = int((Y == 1).sum()), int((Y == 2).sum())
    if n < N:
        den = math.comb(N - 1, n)
        return 1.0 - sum((int(y) / U) * math.comb(N - int(y), n) / den for y in Y)
    if Q1 == 0:
        return 1.0
    if Q2 > 0:
        A = (N - 1) * Q1 / ((N - 1) * Q1 + 2.0 * Q2)
    else:
        A = (N - 1) * (Q1 - 1) / ((N - 1) * (Q1 - 1) + 2.0)
    return 1.0 - (Q1 / U) * A ** (n - N + 1)


def new_state_rate_at(Y, N, n, c2, rare=None):
    """Expected number of states first seen in unit n + 1: rarefaction slope (n < N), Chao2 extrapolation slope (n >= N)."""
    if n < N:
        rare = S.rarefaction_expected(Y, N) if rare is None else rare
        return float(rare[n + 1] - rare[n])
    return S.chao2_extrapolate(c2, N, n - N + 1) - S.chao2_extrapolate(c2, N, n - N)


# ---------------------------------------------------------------------------------------------- discovery
def _split_discovery_ok(I, orders, cfg, rate_max):
    N = I.shape[0]
    rows, ok = [], []
    for n in informative_sizes(N):
        A = I[orders[:, :n]].any(1)
        B = I[orders[:, n:2 * n]]
        bs = B.sum((1, 2)).astype(float)
        known = (B & A[:, None, :]).sum((1, 2))
        with np.errstate(divide="ignore", invalid="ignore"):
            cov = np.where(bs > 0, known / bs, np.nan)
        rate = (B & ~A[:, None, :]).sum(2).mean(1)
        com = B.sum(1) >= max(2, math.ceil(cfg["common_min_share"] * n - 1e-9))
        nc = com.sum(1).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            rec = np.where(nc > 0, (com & A).sum(1) / nc, np.nan)
        mc = float(np.nanmean(cov)) if np.isfinite(cov).any() else float("nan")
        mr = float(rate.mean())
        mrec = float(np.nanmean(rec)) if np.isfinite(rec).any() else float("nan")
        o = bool(np.isfinite(mc) and mc >= cfg["sample_coverage_min"] and mr <= rate_max and (not np.isfinite(mrec) or mrec >= cfg["recovery_common_min"]))
        ok.append(o)
        rows.append(dict(n_units=n, split_cross_coverage_mean=round(mc, 4), split_cross_coverage_p2_5=round(float(np.nanpercentile(cov, 2.5)), 4) if np.isfinite(cov).any() else float("nan"),
                         split_new_states_per_additional_unit_mean=round(mr, 4), split_recovery_of_common_states_mean=round(mrec, 4) if np.isfinite(mrec) else float("nan"),
                         states_seen_in_A_mean=round(float(A.sum(1).mean()), 3), criteria_met_at_n=o, n_splits=int(orders.shape[0])))
    return rows, ok


def discovery_split(I, rng, cfg, unit_name="fish", n_boot=None):
    """Split-sample discovery for one item set. I: (N units, S items) incidence. Returns (rows per informative n, summary)."""
    I = np.asarray(I, bool)
    N = I.shape[0]
    I = I[:, I.any(0)] if I.shape[1] else I
    S_obs = I.shape[1]
    k = cfg["k_successive_increments"]
    rate_max = cfg["new_state_rate_max_per_fish"] if unit_name == "fish" else cfg["new_state_rate_max_per_family"]
    sizes = informative_sizes(N)
    n_inf = sizes[-1] if sizes else 0
    summ = dict(n_units=N, unit=unit_name, n_states_observed=S_obs, largest_informative_n=n_inf, n_informative_sizes=len(sizes), note=REPRO_NOTE)
    if N < cfg["min_units_for_estimate"] or S_obs == 0:
        summ.update(status="NON_IDENTIFIABLE", minimum_units="", minimum_units_text="not estimable",
                    reason="no decided state in any unit" if S_obs == 0 else f"fewer than {cfg['min_units_for_estimate']} units")
        return [], summ
    Y = I.sum(0)
    c2 = chao2_inext(Y, N)
    rare = S.rarefaction_expected(Y, N)
    summ.update(singletons_Q1=c2["Q1"], doubletons_Q2=c2["Q2"], chao2_estimate=round(c2["S_chao2"], 2), chao2_form=c2["chao2_form"],
                chao2_bias_corrected_phaseA=round(c2["S_chao2_bias_corrected"], 2), sample_coverage_at_N=round(c2["coverage"], 4),
                no_variation_among_observed_units=bool((Y == N).all()))
    R = cfg["tail_safeguard"]["split_resamples"]
    rows, ok = _split_discovery_ok(I, S.nested_orders(rng, N, R), cfg, rate_max) if sizes else ([], [])
    for r in rows:
        r["unit"] = unit_name
        r["model_coverage_at_n"] = round(coverage_at(Y, N, r["n_units"]), 4)
        r["model_new_states_per_additional_unit_at_n"] = round(new_state_rate_at(Y, N, r["n_units"], c2, rare), 4)
    i = S.first_sustained(ok, k) if len(sizes) >= k else None
    # bootstrap range
    rs = cfg["range_of_sufficient_sizes"]
    nb = rs["bootstrap_replicates"] if n_boot is None else n_boot
    mins = []
    if len(sizes) >= k and nb:
        for _ in range(nb):
            Ib = I[rng.integers(0, N, N)]
            Ib = Ib[:, Ib.any(0)]
            if Ib.shape[1] == 0:
                mins.append(None)
                continue
            _, okb = _split_discovery_ok(Ib, S.nested_orders(rng, N, rs["split_resamples_per_replicate"]), cfg, rate_max)
            j = S.first_sustained(okb, k)
            mins.append(sizes[j] if j is not None else None)
        summ.update(range_summary(mins, nb))
    else:
        summ.update(bootstrap_replicates=0, sufficient_n_range_text=f"not computed: fewer than {k} informative split sizes")
    if i is not None:
        summ.update(status="EMPIRICALLY_STABILIZED", minimum_units=sizes[i], minimum_units_text=str(sizes[i]), reason="",
                    minimum_units_meaning="smallest n at which two disjoint samples of n units meet the criteria, sustained up to the largest informative n")
        return rows, summ
    need = None
    for n in range(2, int(cfg["extrapolation_factor"] * N) + 1):
        if coverage_at(Y, N, n) >= cfg["sample_coverage_min"] and new_state_rate_at(Y, N, n, c2, rare) <= rate_max:
            need = n
            break
    st, txt = model_status(need, N, n_inf, cfg["extrapolation_factor"], "coverage and new-state-rate model (Chao2 extrapolation)")
    why = (f"split criteria not sustained over {k} successive informative sizes up to {n_inf} {unit_name} per half" if len(sizes) >= k
           else f"only {len(sizes)} informative split size(s) exist with {N} {unit_name} (fewer than {k}): no empirical judgement")
    summ.update(status=st, minimum_units=need if st == "MODEL_EXTRAPOLATION" else "", minimum_units_text=txt, reason=why, model_value=need if need is not None else "")
    return rows, summ


# ---------------------------------------------------------------------------------------------- value (dosage / frequency)
def _split_value_ok(xs, cfg, kind):
    """xs: (..., R, N) values in split order. Returns per informative n: (share split ok, share step ok, p95 |A - B|) with the
    leading axes kept."""
    N = xs.shape[-1]
    cs = np.cumsum(xs, axis=-1)
    share = cfg["share_of_resamples_min"]
    out = []
    for n in informative_sizes(N):
        mA = cs[..., n - 1] / n
        mB = (cs[..., 2 * n - 1] - cs[..., n - 1]) / n
        pooled = cs[..., 2 * n - 1] / (2 * n)
        prev = cs[..., n - 2] / (n - 1)
        d = np.abs(mA - mB)
        step = np.abs(mA - prev)
        if kind == "dosage":
            tol = np.where(np.abs(pooled) < cfg["low_dosage_cut"], cfg["ci_halfwidth_abs_target_low_dosage"], cfg["ci_halfwidth_rel_target"] * np.abs(pooled))
            with np.errstate(divide="ignore", invalid="ignore"):
                step_ok = np.where(np.abs(prev) < cfg["low_dosage_cut"], step <= cfg["mean_change_abs_tolerance_low_dosage"],
                                   step <= cfg["mean_change_rel_tolerance"] * np.abs(prev))
        else:
            tol = cfg["frequency_ci_halfwidth_abs_target"]
            step_ok = step <= cfg["frequency_change_abs_tolerance"] + 1e-12
        s_split = (d <= tol + 1e-12).mean(-1)
        s_step = step_ok.mean(-1)
        out.append((s_split, s_step, np.percentile(d, 95, axis=-1), (s_split >= share) & (s_step >= share)))
    return out


def _orders(rng, shape):
    return np.argsort(rng.random(shape), axis=-1)


def value_split(x, rng, cfg, kind="dosage", unit_name="fish", n_boot=None):
    """Split-sample stabilization of a mean. kind 'dosage', 'frequency' (0 / 1 values) or 'unit_frequency'."""
    x = np.asarray(x, float)
    N = len(x)
    k = cfg["k_successive_increments"]
    sizes = informative_sizes(N)
    n_inf = sizes[-1] if sizes else 0
    summ = dict(n_units=N, unit=unit_name, kind=kind, largest_informative_n=n_inf, n_informative_sizes=len(sizes), note=REPRO_NOTE)
    if N < cfg["min_units_for_estimate"] or not np.isfinite(x).all():
        summ.update(status="NON_IDENTIFIABLE", minimum_units="", minimum_units_text="not estimable", reason=f"fewer than {cfg['min_units_for_estimate']} units with a value")
        return [], summ
    full = float(x.mean())
    sd = float(x.std(ddof=1)) if kind != "frequency" else float(math.sqrt(max(full * (1 - full), 0.0)))
    novar = bool(np.ptp(x) == 0)
    if kind == "dosage":
        tol_full = cfg["ci_halfwidth_abs_target_low_dosage"] if abs(full) < cfg["low_dosage_cut"] else cfg["ci_halfwidth_rel_target"] * abs(full)
    else:
        tol_full = cfg["frequency_ci_halfwidth_abs_target"]
    summ.update(cohort_mean=round(full, 5), cohort_sd=round(sd, 5), split_tolerance_at_cohort_mean=round(tol_full, 5), no_variation_among_observed_units=novar)
    R = cfg["tail_safeguard"]["split_resamples"]
    res = _split_value_ok(x[_orders(rng, (R, N))], cfg, kind) if sizes else []
    rows = [dict(n_units=n, unit=unit_name, share_of_splits_A_B_within_tolerance=round(float(a), 4), share_of_splits_step_change_within_tolerance=round(float(b), 4),
                 abs_difference_A_B_p95=round(float(c), 5), criteria_met_at_n=bool(o), n_splits=R) for n, (a, b, c, o) in zip(sizes, res)]
    ok = [r["criteria_met_at_n"] for r in rows]
    i = S.first_sustained(ok, k) if len(sizes) >= k else None
    rs = cfg["range_of_sufficient_sizes"]
    nb = rs["bootstrap_replicates"] if n_boot is None else n_boot
    if len(sizes) >= k and nb:
        xb = x[rng.integers(0, N, (nb, N))]
        ob = _orders(rng, (nb, rs["split_resamples_per_replicate"], N))
        xs = np.take_along_axis(np.broadcast_to(xb[:, None, :], ob.shape), ob, axis=-1)
        okb = np.array([o for (_, _, _, o) in _split_value_ok(xs, cfg, kind)]).T          # (nb, sizes)
        mins = []
        for b in range(nb):
            j = S.first_sustained(okb[b], k)
            mins.append(sizes[j] if j is not None else None)
        summ.update(range_summary(mins, nb))
    else:
        summ.update(bootstrap_replicates=0, sufficient_n_range_text=f"not computed: fewer than {k} informative split sizes")
    if i is not None:
        summ.update(status="EMPIRICALLY_STABILIZED", minimum_units=sizes[i], minimum_units_text=str(sizes[i]),
                    reason="no variation among the observed units: stabilization is trivial" if novar else "",
                    minimum_units_meaning="smallest n at which two disjoint samples of n units agree within the tolerance, sustained up to the largest informative n")
        return rows, summ
    lim = int(cfg["extrapolation_factor"] * N)
    need = None
    if tol_full > 0:
        raw = 2.0 * (Z * sd / tol_full) ** 2
        need = max(2, int(math.ceil(raw - 1e-9))) if raw <= lim else None
    st, txt = model_status(need, N, n_inf, cfg["extrapolation_factor"], "split-agreement model 1.96 sd sqrt(2 / n) <= tolerance")
    why = (f"split criteria not sustained over {k} successive informative sizes up to {n_inf} {unit_name} per half" if len(sizes) >= k
           else f"only {len(sizes)} informative split size(s) exist with {N} {unit_name} (fewer than {k}): no empirical judgement")
    summ.update(status=st, minimum_units=need if st == "MODEL_EXTRAPOLATION" else "", minimum_units_text=txt, reason=why, model_value=need if need is not None else "")
    return rows, summ


# ---------------------------------------------------------------------------------------------- contrasts
def _split_contrast(Yi, gi, fi, rank, tol, mult=None):
    """Per half size m: (share identifiable, direction agreement of the halves, share both halves within tolerance,
    p95 |b_A - b_B|), arrays over objects. rank: (R, ni) position of each fish in each order."""
    ni = Yi.shape[0]
    out = []
    for m in range(2, ni // 2 + 1):
        WA = (rank < m).astype(float)
        WB = ((rank >= m) & (rank < 2 * m)).astype(float)
        if mult is not None:
            WA, WB = WA * mult, WB * mult
        bA, _, _ = S.slope_weighted(WA, Yi, gi, fi)
        bB, _, _ = S.slope_weighted(WB, Yi, gi, fi)
        ident = np.isfinite(bA).all(1) & np.isfinite(bB).all(1)
        O = Yi.shape[1]
        if ident.sum() == 0:
            out.append((m, 0.0, np.full(O, np.nan), np.full(O, np.nan), np.full(O, np.nan)))
            continue
        a, b = bA[ident], bB[ident]
        out.append((m, float(ident.mean()), (np.sign(a) == np.sign(b)).mean(0), ((np.abs(a) <= tol) & (np.abs(b) <= tol)).mean(0),
                    np.percentile(np.abs(a - b), 95, axis=0)))
    return out


def _ok_matrix(split, cls, cfg):
    """(sizes, O) bool: split criterion per half size and object. cls: array of 'zero' / 'direction' / 'undetermined'."""
    thr = cfg["direction_consistency_min"]
    ok = np.zeros((len(split), len(cls)), bool)
    for i, (m, ident, dagree, small, d95) in enumerate(split):
        if ident < cfg["split_min_share_identifiable"]:
            continue
        with np.errstate(invalid="ignore"):
            ok[i] = np.where(cls == "zero", small >= thr, np.where(cls == "direction", dagree >= thr, False))
    return ok


def contrast_split(Y, g, fam, rng, cfg, n_boot=None):
    """Phase A.1 contrast analysis for the object columns of Y (complete). Returns a dict of arrays / lists:
    effect, boot_lo, boot_hi, boot_direction_consistency (NaN replicates excluded), boot_share_identifiable, within-family
    sd, family-drop values, class, split rows, status, minimum text, reading, bootstrap range."""
    Y = np.asarray(Y, float)
    g = np.asarray(g, float)
    fam = np.asarray(fam)
    tol = cfg["effect_tolerance_abs"]
    k = cfg["k_successive_increments"]
    O = Y.shape[1]
    inf_f = [f for f in np.unique(fam) if np.ptp(g[fam == f]) > 0]
    inf = np.isin(fam, inf_f)
    ni = int(inf.sum())
    res = dict(n_informative_families=len(inf_f), n_informative_fish=ni, informative_families=list(inf_f), largest_informative_half=ni // 2)
    if len(inf_f) < cfg["contrast_min_informative_families"]:
        res.update(status=np.array(["NON_IDENTIFIABLE"] * O), minimum_text=np.array(["not estimable"] * O),
                   reading=np.array([f"fewer than {cfg['contrast_min_informative_families']} families in which the grouping varies"] * O))
        return res
    Yi, gi, fi = Y[inf], g[inf], fam[inf]
    # within-family sd of the target
    resid = Yi.copy()
    for f in inf_f:
        resid[fi == f] -= Yi[fi == f].mean(0)
    wsd = np.sqrt((resid ** 2).sum(0) / max(ni - len(inf_f), 1))
    zero_var = wsd <= cfg["zero_variance_sd"]
    b0 = S.slope_weighted(np.ones((1, ni)), Yi, gi, fi)[0][0]
    sgn = np.sign(b0)
    B = cfg["contrast_bootstrap_resamples"]
    Wb = np.zeros((B, ni))
    for f in inf_f:
        ix = np.where(fi == f)[0]
        draw = rng.integers(0, len(ix), size=(B, len(ix)))
        for j in range(len(ix)):
            np.add.at(Wb, (np.arange(B), ix[draw[:, j]]), 1.0)
    bb = S.slope_weighted(Wb, Yi, gi, fi)[0]
    fin = np.isfinite(bb).all(1)
    bf = bb[fin]
    lo = np.percentile(bf, 2.5, axis=0) if len(bf) else np.full(O, np.nan)
    hi = np.percentile(bf, 97.5, axis=0) if len(bf) else np.full(O, np.nan)
    dirc = (np.sign(bf) == sgn).mean(0) if len(bf) else np.full(O, np.nan)
    lofo = np.array([S.slope_weighted((fi != f).astype(float)[None, :], Yi, gi, fi)[0][0] for f in inf_f])
    drop_nan = ~np.isfinite(lofo).all(0)
    with np.errstate(invalid="ignore"):
        flip = ((np.sign(lofo) != sgn) & np.isfinite(lofo)).any(0)
        drop_max = np.nanmax(np.abs(lofo - b0), axis=0)
    near_zero = (lo >= -tol) & (hi <= tol)
    directional = dirc >= cfg["direction_consistency_min"]
    cls = np.where(near_zero, "zero", np.where(directional, "direction", "undetermined"))
    drop_bad = drop_nan | (flip & ~near_zero) | (drop_max > tol)
    R = cfg["contrast_split_resamples"]
    rank = np.argsort(S.nested_orders(rng, ni, R), axis=1)
    split = _split_contrast(Yi, gi, fi, rank, tol)
    sizes = [s[0] for s in split]
    okm = _ok_matrix(split, cls, cfg)
    rs = cfg["range_of_sufficient_sizes"]
    nb = rs["bootstrap_replicates"] if n_boot is None else n_boot
    mins = np.full((nb, O), np.nan)
    if len(sizes) >= k:
        for b in range(nb):
            mult = np.zeros(ni)
            for f in inf_f:
                ix = np.where(fi == f)[0]
                np.add.at(mult, ix[rng.integers(0, len(ix), len(ix))], 1.0)
            rk = np.argsort(S.nested_orders(rng, ni, rs["split_resamples_per_replicate"]), axis=1)
            okb = _ok_matrix(_split_contrast(Yi, gi, fi, rk, tol, mult[None, :]), cls, cfg)
            for j in range(O):
                i = S.first_sustained(okb[:, j], k)
                if i is not None:
                    mins[b, j] = sizes[i]
    LAB = {"zero": "within tolerance of zero", "direction": "direction consistent", "undetermined": "direction not determined"}
    status, mtxt, reading, rng_txt, bshare = [], [], [], [], []
    for j in range(O):
        r = range_summary([None if not np.isfinite(v) else v for v in mins[:, j]], nb) if len(sizes) >= k and nb else dict(bootstrap_share_stabilized=float("nan"), sufficient_n_range_text=f"not computed: fewer than {k} informative half sizes")
        rng_txt.append(r["sufficient_n_range_text"])
        bshare.append(r["bootstrap_share_stabilized"])
        if zero_var[j]:
            status.append("NON_IDENTIFIABLE")
            mtxt.append("not estimable")
            reading.append("no variation of the target within the informative families (within-family SD about 0): a contrast cannot be estimated")
            continue
        if not np.isfinite(b0[j]) or not len(bf):
            status.append("NON_IDENTIFIABLE")
            mtxt.append("not estimable")
            reading.append("no estimate")
            continue
        i = S.first_sustained(okm[:, j], k) if len(sizes) >= k else None
        if i is not None and not drop_bad[j] and cls[j] != "undetermined":
            status.append("EMPIRICALLY_STABILIZED")
            mtxt.append(f"{sizes[i]} informative fish per disjoint half")
            reading.append(LAB[cls[j]])
            continue
        why = []
        if cls[j] == "undetermined":
            why.append("the full informative set does not determine the class (bootstrap direction below the threshold and interval not within the tolerance)")
        if len(sizes) < k:
            why.append(f"only {len(sizes)} informative half size(s) exist with {ni} informative fish")
        elif i is None and cls[j] != "undetermined":
            why.append(f"split criterion not sustained over {k} successive half sizes up to {ni // 2} fish per half")
        if drop_bad[j]:
            why.append("sensitive to dropping one family" + (" (a family drop is not estimable)" if drop_nan[j] else ""))
        half = (hi[j] - lo[j]) / 2.0
        need = int(math.ceil(ni * (half / tol) ** 2 - 1e-9)) if np.isfinite(half) and half > 0 and not drop_bad[j] else None
        if need is not None and need > cfg["extrapolation_factor"] * ni:
            need = None
        if need is None:
            st, tx = "INSUFFICIENT_SAMPLING", f"> {ni // 2} informative fish per disjoint half; no model value within {cfg['extrapolation_factor']} x the observed informative fish"
        elif need <= ni:
            st, tx = "INSUFFICIENT_SAMPLING", f"> {ni // 2} informative fish per disjoint half (interval-width model value {need} lies inside the observed sample: not empirically supported)"
        else:
            st, tx = "MODEL_EXTRAPOLATION", f"{need} informative fish (interval-width model, same family structure assumed; not shown empirically)"
        status.append(st)
        mtxt.append(tx)
        reading.append(LAB[cls[j]] + "; " + "; ".join(why))
    res.update(effect=b0, boot_lo=lo, boot_hi=hi, boot_direction_consistency=dirc, boot_share_identifiable=float(fin.mean()), within_family_sd=wsd,
               zero_variance=zero_var, family_drop_effects=lofo, family_drop_sign_flip=flip, family_drop_max_abs_change=drop_max, family_drop_not_estimable=drop_nan,
               contrast_class=np.array([LAB[c] for c in cls]), split=split, split_ok=okm, status=np.array(status), minimum_text=np.array(mtxt),
               reading=np.array(reading), sufficient_n_range_text=np.array(rng_txt), bootstrap_share_stabilized=np.array(bshare),
               min_cell_size=min(int(min((gi[fi == f] == v).sum() for v in np.unique(gi[fi == f]))) for f in inf_f))
    return res


# ---------------------------------------------------------------------------------------------- designs
def common_reference(X):
    """ONE reference for every sampling design: the mean over all observed units (same target population weighting)."""
    with np.errstate(invalid="ignore"):
        return np.nanmean(np.asarray(X, float), axis=0)


def near_census(n_distinct_samples, n_samples_drawn, factor=5):
    """A cell whose number of distinct samples is below factor x the samples drawn is a near-census: its agreement with
    any reference built from the same units is partly by construction."""
    return bool(n_distinct_samples < factor * n_samples_drawn)
