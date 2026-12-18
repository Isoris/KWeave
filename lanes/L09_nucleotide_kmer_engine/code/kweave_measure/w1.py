"""WL58 W0 + W1 functions.

W0  cv_expected_n, n_model_cv, exhaustion_limit.
W1  PRIMARY: cluster-robust CI of the mean at the available n, effective n, fish needed per design from the copy's
    own between-fish spread and the family structure (transfers to a new sample).
    VALIDATION: held-out coverage (leave-families-out; split halves of fish).
    DESCRIPTIVE: subsampling loss curves = closeness to this cohort's mean, beside the CV-based expected curve.
All functions take X (N fish, O objects) and work on the O objects at once."""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy import stats

from . import phaseb as PB
from . import empirical as E

Z = 1.959964
Z80 = 0.841621
LABEL_LOSS = "closeness to this cohort's mean (descriptive; fixed by the copy's CV and N; never a sufficient sample size)"


# ---------------------------------------------------------------------------------------------- W0
def expected_sd(S, N, n):
    """sd of the mean of n units drawn without replacement from N, minus the full mean: S x sqrt((N - n) / (n N))."""
    return np.asarray(S, float) * math.sqrt(max(N - n, 0) / (n * N))


def cv_expected_n(S, tol, N, g, k=3):
    """Expected stabilisation n of the B3.3 rule from S and N alone. Returns (n or NaN, True when the run begins at the
    third-last grid step or earlier)."""
    ok = [bool(Z * float(expected_sd(S, N, n)) <= tol + 1e-12) for n in g]
    i, good, _ = E.stable_run(ok, k)
    return (g[i] if good else float("nan")), bool(good)


def n_model_cv(S, tol):
    """ceil((1.96 S / tol)^2): fish for a new iid sample; the transportable quantity."""
    S, tol = np.asarray(S, float), np.asarray(tol, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.ceil((Z * S / tol) ** 2 - 1e-9)


def exhaustion_limit(family_sizes, cap=3):
    return int(sum(min(int(s), cap) for s in family_sizes))


# ---------------------------------------------------------------------------------------------- W1 primary
def eps_target(mean, cfg):
    mean = np.asarray(mean, float)
    return np.where(np.abs(mean) < cfg["low_dosage_cut"], cfg["ci_halfwidth_abs_target_low_dosage"], cfg["ci_halfwidth_rel_target"] * np.abs(mean))


def cluster_mean(X, fam_rows):
    """Mean over fish with the cluster-robust (CR1) standard error, families as clusters. Returns dict of (O) arrays:
    mean, se, df, t, halfwidth, S (sd between fish, ddof 1), se_iid, deff_observed, n_eff."""
    N = sum(len(r) for r in fam_rows)
    G = len(fam_rows)
    rows = np.concatenate(fam_rows)
    m = X[rows].mean(0)
    T = np.array([(X[r] - m).sum(0) for r in fam_rows])
    var = (G / (G - 1.0)) * (T ** 2).sum(0) / N ** 2 if G > 1 else np.full(X.shape[1], np.nan)
    S = X[rows].std(0, ddof=1) if N > 1 else np.full(X.shape[1], np.nan)
    t = float(stats.t.ppf(0.975, G - 1)) if G > 1 else float("nan")
    with np.errstate(divide="ignore", invalid="ignore"):
        deff = np.where(S > 0, var / (S ** 2 / N), np.nan)
        neff = np.where(deff > 0, N / deff, np.nan)
    return dict(mean=m, se=np.sqrt(var), df=G - 1, t=t, halfwidth=t * np.sqrt(var), S=S, se_iid=S / math.sqrt(N), deff_observed=deff, n_eff=neff, N=N, G=G)


def components(X, fam_rows):
    """One-way random effects: s2_between, s2_within, ICC (floored at 0), model design effect of the cohort."""
    vc = PB.variance_components(X, fam_rows)
    n = np.array([len(r) for r in fam_rows], float)
    N = n.sum()
    p2 = float(((n / N) ** 2).sum())
    s2b, s2w = vc["sigma2_between"], vc["sigma2_within"]
    tot = s2b + s2w
    with np.errstate(divide="ignore", invalid="ignore"):
        icc = np.where(tot > 0, s2b / tot, 0.0)
    m_w = float((n ** 2).sum() / N)
    return dict(s2_between=s2b, s2_within=s2w, s2_total=tot, icc=icc, sum_p2=p2, m_w=m_w, deff_model=1.0 + (m_w - 1.0) * icc)


def fish_needed(vc, S, eps):
    """Fish needed per design for a CI half-width <= eps (z-based). Returns dict of (O) arrays; inf = not reachable."""
    tot, icc, p2 = vc["s2_total"], vc["icc"], vc["sum_p2"]
    with np.errstate(divide="ignore", invalid="ignore"):
        iid = np.ceil((Z * S / eps) ** 2 - 1e-9)
        unrel = np.ceil(Z ** 2 * tot / eps ** 2 - 1e-9)
        den = eps ** 2 - Z ** 2 * tot * icc * p2
        rnd = np.where(den > 0, np.ceil(Z ** 2 * tot * (1.0 - icc * p2) / den - 1e-9), np.inf)
        F = np.ceil(Z ** 2 * (vc["s2_between"] + vc["s2_within"] / 3.0) / eps ** 2 - 1e-9)
    return dict(iid_CV_based=np.maximum(iid, 1), unrelated_fish=np.maximum(unrel, 1), random_fish_cohort_family_structure=np.maximum(rnd, 1),
                family_balanced_new_families_m3=np.maximum(3 * F, 3), families_needed_m3=np.maximum(F, 1))


DESIGNS = ("unrelated_fish", "random_fish_cohort_family_structure", "family_balanced_new_families_m3")


def halfwidth_model(vc, n, design):
    """Model CI half-width (z-based) at n fish under a design. (O)."""
    tot, icc = vc["s2_total"], vc["icc"]
    if design == "unrelated_fish":
        var = tot / n
    elif design == "random_fish_cohort_family_structure":
        var = tot * (1.0 + (n - 1.0) * vc["sum_p2"] * icc) / n
    elif design == "family_balanced_new_families_m3":
        var = (vc["s2_between"] + vc["s2_within"] / 3.0) / (n / 3.0)
    else:
        raise ValueError(design)
    return Z * np.sqrt(var)


def bootstrap_needed(X, fam_rows, cfg, rng, n_boot=300):
    """Sampling-sufficiency interval: cluster bootstrap (families with replacement) of the fish needed. Returns
    {design: (lo, hi)} with (O) arrays; inf kept."""
    G = len(fam_rows)
    out = {k: [] for k in ("iid_CV_based",) + DESIGNS}
    for _ in range(n_boot):
        pick = rng.integers(0, G, G)
        rows, fr, at = [], [], 0
        for j in pick:
            rows.append(fam_rows[j])
            fr.append(np.arange(at, at + len(fam_rows[j])))
            at += len(fam_rows[j])
        Xb = X[np.concatenate(rows)]
        vc = components(Xb, fr)
        need = fish_needed(vc, Xb.std(0, ddof=1), eps_target(Xb.mean(0), cfg))
        for k in out:
            out[k].append(need[k])
    res = {}
    for k, v in out.items():
        v = np.array(v, float)
        v = np.where(np.isnan(v), np.inf, v)
        res[k] = (np.percentile(v, 2.5, axis=0, method="lower"), np.percentile(v, 97.5, axis=0, method="higher"))
    return res


# ---------------------------------------------------------------------------------------------- other intervals
def wilson(k, n):
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + Z ** 2 / n
    c = (p + Z ** 2 / (2 * n)) / den
    h = Z * math.sqrt(p * (1 - p) / n + Z ** 2 / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def absence_frequency(cls_col, fam_rows, absent="a", undecided="u"):
    """Frequency of the absent class among decided fish; Wilson on the effective n (design effect of the indicator)."""
    dec = cls_col != undecided
    y = (cls_col == absent).astype(float)
    nd, k = int(dec.sum()), int((y * dec).sum())
    if nd == 0:
        return dict(n_decided=0, n_undecided=int((~dec).sum()), n_absent=0, frequency=float("nan"), lo=float("nan"), hi=float("nan"), deff=float("nan"), n_eff=0.0)
    fr = [r[dec[r]] for r in fam_rows]
    fr = [r for r in fr if len(r)]
    deff = 1.0
    if len(fr) > 1 and 0 < k < nd:
        vc = components(y[:, None], fr)
        deff = max(1.0, float(vc["deff_model"][0]))
    ne = nd / deff
    lo, hi = wilson(k / nd * ne, ne)
    return dict(n_decided=nd, n_undecided=int((~dec).sum()), n_absent=k, frequency=k / nd, lo=lo, hi=hi, deff=deff, n_eff=ne)


def contrast_cr(X, g, fam_rows):
    """OLS slope of every object on g (group indicator or dose) with cluster-robust se (CR1). Fish with NaN g are left
    out. Returns dict: effect, se, lo, hi, df, t, n_fish, n_families (O)."""
    keep = np.isfinite(g)
    fr = [r[keep[r]] for r in fam_rows]
    fr = [r for r in fr if len(r)]
    rows = np.concatenate(fr)
    G = len(fr)
    gc = g[rows] - g[rows].mean()
    sxx = float((gc ** 2).sum())
    O = X.shape[1]
    if sxx <= 0 or G < 3:
        nan = np.full(O, np.nan)
        return dict(effect=nan, se=nan, lo=nan, hi=nan, df=G - 1, t=float("nan"), n_fish=len(rows), n_families=G)
    Y = X[rows]
    b = (gc[:, None] * (Y - Y.mean(0))).sum(0) / sxx
    res = Y - Y.mean(0) - gc[:, None] * b
    pos = {r: i for i, r in enumerate(rows)}
    T = np.array([(gc[[pos[r] for r in f]][:, None] * res[[pos[r] for r in f]]).sum(0) for f in fr])
    var = (G / (G - 1.0)) * (T ** 2).sum(0) / sxx ** 2
    t = float(stats.t.ppf(0.975, G - 1))
    se = np.sqrt(var)
    return dict(effect=b, se=se, lo=b - t * se, hi=b + t * se, df=G - 1, t=t, n_fish=len(rows), n_families=G)


def power_at(delta, se, t):
    return stats.norm.cdf(np.abs(delta) / se - t)


def technical(lo, hi):
    """Median per-fish half-width and mean technical variance per object."""
    hw = (hi - lo) / 2.0
    sd = (hi - lo) / (2.0 * Z)
    return np.nanmedian(hw, 0), np.nanmean(sd ** 2, 0)


# ---------------------------------------------------------------------------------------------- held-out validation
def family_partitions(G, rng, n_part=200):
    """Disjoint family sets (floor(G / 2), rest). All distinct partitions when there are fewer than n_part."""
    h = G // 2
    total = math.comb(G, h) // (2 if G % 2 == 0 else 1)
    if total <= n_part:
        out = []
        for a in itertools.combinations(range(G), h):
            if G % 2 == 0 and 0 not in a:
                continue
            out.append((list(a), [j for j in range(G) if j not in a]))
        return out, True
    out = []
    for _ in range(n_part):
        o = rng.permutation(G)
        out.append((list(o[:h]), list(o[h:])))
    return out, False


def _sub(fam_rows, rows_keep):
    keep = set(int(r) for r in rows_keep)
    fr = [np.array([r for r in f if int(r) in keep], int) for f in fam_rows]
    return [f for f in fr if len(f)]


def heldout(X, parts, eps):
    """parts: list of (fam_rows_train, fam_rows_test). Returns dict of (O) arrays: coverage (interval for a held-out
    mean, both uncertainties), agreement (difference within eps), naive (held-out mean inside the training CI),
    n_partitions."""
    O = X.shape[1]
    cov, agr, nai = np.zeros(O), np.zeros(O), np.zeros(O)
    n = 0
    for fa, fb in parts:
        if len(fa) < 2 or len(fb) < 2:
            continue
        a, b = cluster_mean(X, fa), cluster_mean(X, fb)
        t = float(stats.t.ppf(0.975, min(a["G"], b["G"]) - 1))
        d = np.abs(a["mean"] - b["mean"])
        cov += d <= t * np.sqrt(a["se"] ** 2 + b["se"] ** 2) + 1e-12
        agr += d <= eps + 1e-12
        nai += d <= a["halfwidth"] + 1e-12
        n += 1
    n = max(n, 1)
    return dict(coverage=cov / n, agreement=agr / n, naive=nai / n, n_partitions=n)


def parts_leave_families_out(fam_rows, rng, n_part=200):
    P, exhaustive = family_partitions(len(fam_rows), rng, n_part)
    return [([fam_rows[j] for j in a], [fam_rows[j] for j in b]) for a, b in P], exhaustive


def parts_split_fish(fam_rows, rng, n_part=200):
    N = sum(len(r) for r in fam_rows)
    out = []
    for _ in range(n_part):
        o = rng.permutation(N)
        h = N // 2
        out.append((_sub(fam_rows, o[:h]), _sub(fam_rows, o[h:2 * h])))
    return out


# ---------------------------------------------------------------------------------------------- descriptive loss curves
def draw_unrelated(rng, fam_rows, n, R):
    """(R, n): one fish per family, n <= number of families."""
    G = len(fam_rows)
    out = np.empty((R, n), int)
    for r in range(R):
        fams = rng.permutation(G)[:n]
        out[r] = [fam_rows[j][rng.integers(len(fam_rows[j]))] for j in fams]
    return out


def loss_curve(X, idx_by_n, g):
    """Per grid step: Q95 and median of |mean of the drawn fish - full mean| (O)."""
    full = X.mean(0)
    out = []
    for n, idx in zip(g, idx_by_n):
        d = np.abs(X[idx].mean(1) - full[None, :])
        out.append(dict(n=n, q95=np.percentile(d, 95, axis=0), median=np.median(d, 0)))
    return out


# ---------------------------------------------------------------------------------------------- classes
def limitation_class(resolved, near_constant, tech_var, S, threshold=0.5):
    if resolved and near_constant:
        return "no detectable variation (precision adequate)"
    if resolved:
        return "resolved at N"
    if S > 0 and tech_var >= threshold * S ** 2:
        return "identifiable but poorly measured"
    return "identifiable but insufficiently sampled"


def design_mdd(S, deff, N):
    """Minimum detectable difference between two equal independent groups of N / 2 fish, alpha 0.05, power 0.8."""
    return (Z + Z80) * np.sqrt(4.0 * (np.asarray(S, float) ** 2) * np.asarray(deff, float) / N)
