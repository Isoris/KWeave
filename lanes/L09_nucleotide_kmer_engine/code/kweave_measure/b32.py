"""WL58 phase B3.2 functions. Fixes after the verify-defeat of checkpoint 2; kweave05 is not edited.

F1  independence_null: per-copy observed rates, same membership, the same statistic as for the data.
F4  rarefied_share_seen_w / paired_bootstrap_coverage_w: the multiplicities weight the prevalence (bootstrap of W fish).
F2  permuted_control: copy columns permuted independently across the fish.
F3  k_configuration_control: K configurations + interval noise; fit_k interprets an observed coverage.
F6  seed_noise_reading: no difference is called where the seed spread is unmeasured; no reading says 'earlier'."""
from __future__ import annotations

import math

import numpy as np

from . import sufficiency as S
from . import sufficiency2 as S2
from . import sufficiency3 as S3
from . import phaseb as PB

Z = 1.959964
STAB = ("STABLE_MEASUREMENT", "NO_DETECTABLE_VARIATION")
PER_HALF = "per half; total = 2 x value"


# ---------------------------------------------------------------------------------------------- F4
def rarefied_share_seen_w(I, w, ns):
    """Share of the items of the bootstrap sample seen in n fish drawn without replacement from the multiset of
    W = sum(w) fish (multiplicities w, integers). Item with weighted count y: unseen with probability
    C(W - y, n) / C(W, n). Items with y = 0 leave the denominator. With w = 1 this is PB.rarefied_share_seen."""
    w = np.asarray(w, float)
    W = int(round(w.sum()))
    Y = np.rint(w @ I.astype(float)).astype(int)
    Y = Y[Y > 0]
    out = []
    for n in ns:
        if n > W or len(Y) == 0:
            out.append(float("nan"))
            continue
        den = math.comb(W, n)
        out.append(float(np.mean([1.0 - math.comb(W - int(y), n) / den for y in Y])))
    return out


def missing_difference(Ia, Ib, w, ns):
    a = rarefied_share_seen_w(Ia, w, ns)
    b = rarefied_share_seen_w(Ib, w, ns)
    return [(1 - x) - (1 - y) for x, y in zip(a, b)]


def paired_bootstrap_coverage_w(Ia, Ib, rng, ns, n_boot=200):
    """Paired bootstrap of (missing share of a) - (missing share of b): the same multiplicities for both levels."""
    N = Ia.shape[0]
    one = np.ones(N)
    pa, pb = rarefied_share_seen_w(Ia, one, ns), rarefied_share_seen_w(Ib, one, ns)
    d = np.array([missing_difference(Ia, Ib, S3._weights(rng, 1, N)[0], ns) for _ in range(n_boot)], float)
    out = []
    for j, n in enumerate(ns):
        v = d[:, j][np.isfinite(d[:, j])]
        out.append(dict(n_fish=n, missing_a=1 - pa[j], missing_b=1 - pb[j], observed=(1 - pa[j]) - (1 - pb[j]),
                        lo=float(np.percentile(v, 2.5)) if len(v) else float("nan"), hi=float(np.percentile(v, 97.5)) if len(v) else float("nan"),
                        sd=float(v.std()) if len(v) else float("nan"), n_replicates=len(v)))
    return out


def interval_call(lo, hi):
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "not computed"
    return "interval above 0" if lo > 0 else ("interval below 0" if hi < 0 else "interval includes 0")


# ---------------------------------------------------------------------------------------------- F1
def independence_null(Ic, member, rng, ns, n_sim=300):
    """Ic (N fish, C copies carrying the layer) bool; member (C, G) bool. Null: every copy independent across fish and
    across copies, presence probability = observed rate of the copy. Returns per n: observed, null mean / lo / hi,
    observed minus null, two-sided empirical p, reading."""
    N = Ic.shape[0]
    one = np.ones(N)
    obs = missing_difference(Ic, PB.group_incidence(Ic, member), one, ns)
    p = Ic.mean(0)
    sims = np.empty((n_sim, len(ns)))
    for s in range(n_sim):
        Zc = rng.random(Ic.shape) < p
        sims[s] = missing_difference(Zc, PB.group_incidence(Zc, member), one, ns)
    out = []
    for j, n in enumerate(ns):
        v = sims[:, j][np.isfinite(sims[:, j])]
        o = obs[j]
        if not len(v) or not np.isfinite(o):
            out.append(dict(n_fish=n, observed=o, null_mean=float("nan"), null_lo=float("nan"), null_hi=float("nan"), observed_minus_null=float("nan"), p_two_sided=float("nan"),
                            reading="not computed", n_simulations=len(v)))
            continue
        lo, hi = float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
        eps = 1e-12
        pl = (1 + (v <= o + eps).sum()) / (len(v) + 1)
        pu = (1 + (v >= o - eps).sum()) / (len(v) + 1)
        out.append(dict(n_fish=n, observed=o, null_mean=float(v.mean()), null_lo=lo, null_hi=hi, observed_minus_null=o - float(v.mean()),
                        p_two_sided=float(min(1.0, 2 * min(pl, pu))), reading=null_reading(o, lo, hi), n_simulations=len(v)))
    return out


def null_reading(obs, lo, hi, eps=1e-12):
    if obs < lo - eps:
        return "co-absence: the items are missed more often than independence predicts"
    if obs > hi + eps:
        return "complementary: the items are missed less often than independence predicts"
    return "at the independence value: grouping alone gives this difference"


def bh(p):
    """Benjamini-Hochberg q values (NaN kept)."""
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    ok = np.where(np.isfinite(p))[0]
    if not len(ok):
        return q
    o = ok[np.argsort(p[ok])]
    m = len(o)
    v = p[o] * m / np.arange(1, m + 1)
    v = np.minimum.accumulate(v[::-1])[::-1]
    q[o] = np.minimum(v, 1.0)
    return q


# ---------------------------------------------------------------------------------------------- F2 / F3
def coverage_curve(D, tau, rng, cov_min, k, n_splits=200):
    """Label-free neighbour coverage with fish as units, no bootstrap range. Returns (sizes, mean coverage per size,
    minimum per half or None)."""
    N = D.shape[0]
    sizes = S2.informative_sizes(N)
    near = D <= tau
    o = S.nested_orders(rng, N, n_splits)
    cov = []
    for n in sizes:                       # vectorised over the splits; same definition as PB._neighbour_cov with unit weights
        a, b = o[:, :n], o[:, n:2 * n]
        cov.append(float(near[b[:, :, None], a[:, None, :]].any(2).mean(1).mean()))
    i = S.first_sustained([bool(np.isfinite(c) and c >= cov_min) for c in cov], k) if len(sizes) >= k else None
    return sizes, cov, (sizes[i] if i is not None else None)


def permute_columns(X, rng):
    return np.column_stack([X[rng.permutation(X.shape[0]), j] for j in range(X.shape[1])])


def _summ(covs, mins, extra=None):
    covs = np.asarray(covs, float)
    ok = [m for m in mins if m is not None]
    d = dict(coverage_at_largest_half_mean=float(covs.mean()), coverage_at_largest_half_min=float(covs.min()), coverage_at_largest_half_max=float(covs.max()),
             share_of_replicates_reaching_the_criteria=len(ok) / len(mins), minimum_per_half_median=float(np.median(ok)) if ok else float("nan"),
             minimum_per_half_min=float(min(ok)) if ok else float("nan"), minimum_per_half_max=float(max(ok)) if ok else float("nan"), n_replicates=len(mins))
    d.update(extra or {})
    return d


def permuted_control(X, tau, rng, cov_min, k, n_perm=20, n_splits=200):
    covs, mins, share = [], [], []
    iu = np.triu_indices(X.shape[0], 1)
    for _ in range(n_perm):
        D = PB.config_distance(permute_columns(X, rng))
        _, cov, mn = coverage_curve(D, tau, rng, cov_min, k, n_splits)
        covs.append(cov[-1])
        mins.append(mn)
        share.append(float((D[iu] <= tau).mean()))
    return _summ(covs, mins, dict(share_of_fish_pairs_within_tolerance_mean=float(np.mean(share))))


def k_configuration_data(X, lo, hi, K, rng):
    """K observed fish as configurations, near-equal numbers of fish per configuration, interval noise, floor 0."""
    N = X.shape[0]
    sd = (hi - lo) / (2.0 * Z)
    sd = np.where(np.isfinite(sd), np.maximum(sd, 0.0), 0.0)
    src = rng.choice(N, K, replace=False)
    lab = rng.permutation(np.arange(N) % K)
    return np.maximum(X[src[lab]] + rng.normal(size=X.shape) * sd[src[lab]], 0.0), lab


def k_configuration_control(X, lo, hi, K, tau, rng, cov_min, k, n_rep=10, n_splits=200):
    covs, mins = [], []
    for _ in range(n_rep):
        Y, _ = k_configuration_data(X, lo, hi, K, rng)
        _, cov, mn = coverage_curve(PB.config_distance(Y), tau, rng, cov_min, k, n_splits)
        covs.append(cov[-1])
        mins.append(mn)
    return _summ(covs, mins, dict(K=K))


def fit_k(rows, observed):
    """rows: outputs of k_configuration_control (ascending K). K whose replicate range contains the observed coverage;
    else the two neighbouring K by mean coverage. Returns (list of K, text)."""
    inside = [r["K"] for r in rows if r["coverage_at_largest_half_min"] - 1e-9 <= observed <= r["coverage_at_largest_half_max"] + 1e-9]
    if inside:
        return inside, (f"observed coverage {observed:.3f} lies inside the replicate range of K = {', '.join(map(str, inside))} equal-frequency configurations")
    below = [r["K"] for r in rows if r["coverage_at_largest_half_mean"] < observed]      # more configurations than fit
    above = [r["K"] for r in rows if r["coverage_at_largest_half_mean"] >= observed]
    if not below:
        return [], f"observed coverage {observed:.3f} is below every control (K up to {rows[-1]['K']}): fewer near neighbours than even K = {rows[-1]['K']} gives"
    if not above:
        return [], f"observed coverage {observed:.3f} is above every control"
    return [max(above), min(below)], f"observed coverage {observed:.3f} lies between K = {max(above)} and K = {min(below)} (inside no replicate range)"


def power_limit(rows):
    ok = [r["K"] for r in rows if r["share_of_replicates_reaching_the_criteria"] >= 1.0]
    return max(ok) if ok else None


# ---------------------------------------------------------------------------------------------- F6
def seed_noise_reading(st_copy, st_item, min_copy, min_item, n_seed_replicates, seed_min, seed_max, statuses_mixed=False):
    """Description of the two levels' minimum n; never 'earlier'. A difference is described only when the copy level
    has >= 2 seed replicates of the same copy matrix."""
    if st_copy == "NO_DETECTABLE_VARIATION" and st_item == "NO_DETECTABLE_VARIATION":
        return "both levels constant across the fish"
    if st_copy not in STAB and st_item not in STAB:
        return "neither level meets the criteria within the informative sizes"
    if st_item == "NO_DETECTABLE_VARIATION" or st_copy == "NO_DETECTABLE_VARIATION" or (st_copy in STAB) != (st_item in STAB):
        if statuses_mixed:
            return "the copy level changes status with the split seed: no difference called"
        return f"statuses differ (copy level {st_copy}; item level {st_item}): listed, not a finding (grouping alone gives larger items that vary less)"
    if n_seed_replicates < 2:
        return "no difference called: seed spread unmeasured"
    if min_item < seed_min:
        return "minimum n of the item level below the seed range of the copy level (grouping alone gives this; item-level seed noise not measured)"
    if min_item > seed_max:
        return "minimum n of the item level above the seed range of the copy level (item-level seed noise not measured)"
    return "minimum n of the item level inside the seed range of the copy level: no difference"


def support_note(share):
    if share is None or not np.isfinite(share):
        return "bootstrap support not computed"
    if share < 0.5:
        return f"STABLE in the cohort; holds in a minority of bootstrap replicates (share {share:.3f})"
    return f"STABLE in the cohort; holds in {share:.3f} of bootstrap replicates"


def chao2_note(n_classes, q1, q2):
    try:
        n_classes, q1, q2 = int(float(n_classes)), int(float(q1)), int(float(q2))
    except (TypeError, ValueError):
        return ""
    if n_classes > 0 and q1 == n_classes:
        return "degenerate bound: every observed class is a singleton; the bias-corrected Chao2 value is not an estimate"
    if q2 == 0 and q1 > 0:
        return "degenerate form: no doubleton; bias-corrected Chao2 bound, not an estimate"
    return ""
