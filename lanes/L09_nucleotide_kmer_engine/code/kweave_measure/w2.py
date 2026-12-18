"""WL58 W2 functions: repertoire groups, unphased configurations, within- against between-group variation by
resolution, residual against features and pedigree. Generic: every function takes matrices (fish x items) and label
arrays; nothing is specific to a locus."""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------------------------- resolutions
def aggregate(X, member):
    """Dosage of the items of a layer: sum over member copies. X (N, C); member (C, I) bool, may overlap."""
    return X @ member.astype(float)


def composition(F):
    """Shares of the row total (rows with total 0 give NaN)."""
    tot = F.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(tot > 0, F / tot, np.nan)


# ---------------------------------------------------------------------------------------------- variance partition
def onehot(labels):
    labels = np.asarray(labels)
    lv = sorted(set(labels.tolist()))
    return np.array([[x == v for v in lv] for x in labels], float)


def rss(Y, D=None):
    """Residual sum of squares of every column of Y after least squares on an intercept and D."""
    A = np.ones((Y.shape[0], 1)) if D is None else np.column_stack([np.ones(Y.shape[0]), D])
    beta, *_ = np.linalg.lstsq(A, Y, rcond=None)
    return ((Y - A @ beta) ** 2).sum(0)


def partition(Y, group, family):
    """Sums of squares per column. group may be None (no group defined). Sequential, both orders:
    total = group + family given group + residual = family + group given family + residual."""
    Dg = None if group is None else onehot(group)
    Df = onehot(family)
    tot = rss(Y)
    r_f = rss(Y, Df)
    out = dict(ss_total=tot, ss_family=tot - r_f)
    if Dg is None:
        nan = np.full(Y.shape[1], np.nan)
        out.update(ss_group=nan, ss_family_given_group=tot - r_f, ss_group_given_family=nan, ss_residual=r_f)
        return out
    r_g = rss(Y, Dg)
    r_gf = rss(Y, np.column_stack([Dg, Df]))
    out.update(ss_group=tot - r_g, ss_family_given_group=r_g - r_gf, ss_group_given_family=r_f - r_gf, ss_residual=r_gf)
    return out


PARTS = ("ss_group", "ss_family_given_group", "ss_residual", "ss_family", "ss_group_given_family")


def shares(p):
    """Trace shares (items weighted by their variance) and item-mean shares (items weighted equally; items without
    variance left out)."""
    tot = p["ss_total"]
    ok = tot > 1e-18
    out = {}
    for k in PARTS:
        out[k.replace("ss_", "share_") + "_trace"] = float(np.nansum(p[k][ok]) / tot[ok].sum()) if ok.any() and np.isfinite(p[k][ok]).any() else float("nan")
        out[k.replace("ss_", "share_") + "_item_mean"] = float(np.nanmean(p[k][ok] / tot[ok])) if ok.any() and np.isfinite(p[k][ok]).any() else float("nan")
    out["n_items_with_variance"] = int(ok.sum())
    return out


def boot_shares(Y, group, family, fam_rows, rng, n_boot=300):
    """Cluster bootstrap (families with replacement; a family drawn twice enters as two families). Returns
    {share name: (lo, hi)} percentiles 2.5 / 97.5."""
    G = len(fam_rows)
    acc = {}
    for _ in range(n_boot):
        pick = rng.integers(0, G, G)
        rows = np.concatenate([fam_rows[j] for j in pick])
        fam = np.concatenate([np.full(len(fam_rows[j]), i) for i, j in enumerate(pick)])
        g = None if group is None else np.asarray(group)[rows]
        if g is not None and len(set(g.tolist())) < 2:
            continue
        s = shares(partition(Y[rows], g, fam))
        for k, v in s.items():
            acc.setdefault(k, []).append(v)
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for k, v in acc.items() if np.isfinite(v).any()}


def perm_family_within_group(Y, group, family, rng, n_perm=1999):
    """Permutation p of the family share given the group: fish permuted within the group (families keep their sizes).
    Statistic: item-mean share of SS(family | group). Returns (observed, null mean, p)."""
    family = np.asarray(family)
    grp = np.zeros(len(family), int) if group is None else np.asarray(group)

    def stat(f):
        return shares(partition(Y, None if group is None else grp, f))["share_family_given_group_item_mean"]
    obs = stat(family)
    idx = [np.where(grp == v)[0] for v in sorted(set(grp.tolist()))]
    null = np.empty(n_perm)
    for b in range(n_perm):
        f = family.copy()
        for r in idx:
            f[r] = family[rng.permutation(r)]
        null[b] = stat(f)
    return float(obs), float(null.mean()), float((1 + (null >= obs - 1e-12).sum()) / (n_perm + 1))


# ---------------------------------------------------------------------------------------------- residual against features
def within_group_residual(X, group):
    """Per-copy residual after the group mean (or the grand mean when group is None), divided by the pooled
    within-group sd of the copy. Copies without within-group variance are returned as zeros with keep = False."""
    R = X.astype(float).copy()
    if group is None:
        R -= R.mean(0)
        df = len(R) - 1
    else:
        g = np.asarray(group)
        for v in set(g.tolist()):
            R[g == v] -= R[g == v].mean(0)
        df = len(R) - len(set(g.tolist()))
    sd = np.sqrt((R ** 2).sum(0) / df)
    keep = sd > 1e-9
    R[:, keep] /= sd[keep]
    R[:, ~keep] = 0.0
    return R, keep


def captured(R, member):
    """Share of the squared standardised residuals (fish x copies) reproduced, fish by fish, by (a) one value common to
    all copies and (b) in addition one value per item of the layer (least squares over the copies; items may overlap).
    Returns (share_common, share_added_by_layer)."""
    C = R.shape[1]
    one = np.ones((C, 1))
    tot = float((R ** 2).sum())
    r0 = R - R.mean(1, keepdims=True)
    A = np.column_stack([one, member.astype(float)])
    beta, *_ = np.linalg.lstsq(A, R.T, rcond=None)
    r1 = R.T - A @ beta
    s0 = 1.0 - float((r0 ** 2).sum()) / tot
    s1 = 1.0 - float((r1 ** 2).sum()) / tot
    return s0, s1 - s0


def captured_null(R, member, rng, n_perm=999):
    """Null of the layer's added share: the copies are permuted over the rows of the membership matrix (item sizes and
    overlaps kept). Returns dict observed / null mean / null p95 / p (upper) / share_common."""
    s0, obs = captured(R, member)
    null = np.array([captured(R, member[rng.permutation(member.shape[0])])[1] for _ in range(n_perm)])
    return dict(share_common_to_all_copies=s0, share_added_by_layer=obs, null_mean=float(null.mean()), null_p95=float(np.percentile(null, 95)),
                p_upper=float((1 + (null >= obs - 1e-12).sum()) / (n_perm + 1)), n_perm=n_perm)


# ---------------------------------------------------------------------------------------------- total-dosage mixture
def _ll(x, w, mu, sd):
    d = np.exp(-0.5 * ((x[:, None] - mu[None]) / sd[None]) ** 2) / (sd[None] * np.sqrt(2 * np.pi))
    return d * w[None]


def mixture_1d(x, n_iter=500):
    """One against two Gaussian components (unequal variances) on a 1-D value. Returns dict: bic1, bic2,
    delta_bic (bic1 - bic2; positive favours two), means, sds, weights, posterior_upper (N), label (0 lower / 1 upper)."""
    x = np.asarray(x, float)
    n = len(x)
    floor = max(1e-6 * x.var(), 1e-12)
    l1 = float(np.log(_ll(x, np.array([1.0]), np.array([x.mean()]), np.array([x.std()]))).sum())
    bic1 = -2 * l1 + 2 * np.log(n)
    hi = x > np.median(x)
    mu = np.array([x[~hi].mean(), x[hi].mean()])
    sd = np.array([max(x[~hi].std(), np.sqrt(floor)), max(x[hi].std(), np.sqrt(floor))])
    w = np.array([0.5, 0.5])
    for _ in range(n_iter):
        d = _ll(x, w, mu, sd)
        r = d / d.sum(1, keepdims=True)
        nk = r.sum(0)
        w = nk / n
        mu = (r * x[:, None]).sum(0) / nk
        sd = np.sqrt(np.maximum((r * (x[:, None] - mu[None]) ** 2).sum(0) / nk, floor))
    d = _ll(x, w, mu, sd)
    l2 = float(np.log(d.sum(1)).sum())
    bic2 = -2 * l2 + 5 * np.log(n)
    r = d / d.sum(1, keepdims=True)
    o = np.argsort(mu)
    return dict(bic1=bic1, bic2=bic2, delta_bic=bic1 - bic2, means=mu[o], sds=sd[o], weights=w[o], posterior_upper=r[:, o[1]], label=(r[:, o[1]] > 0.5).astype(int))


# ---------------------------------------------------------------------------------------------- configurations
def components_labels(near):
    """Connected components of a boolean adjacency (N, N). Returns labels (N)."""
    n = near.shape[0]
    lab = -np.ones(n, int)
    k = 0
    for i in range(n):
        if lab[i] >= 0:
            continue
        stack = [i]
        lab[i] = k
        while stack:
            a = stack.pop()
            for b in np.where(near[a] & (lab < 0))[0]:
                lab[b] = k
                stack.append(b)
        k += 1
    return lab


def mean_pair_distance(D, a, b=None):
    """Mean distance between distinct fish of set a, or between the fish of a and of b."""
    a = np.asarray(a)
    if b is None:
        if len(a) < 2:
            return float("nan")
        sub = D[np.ix_(a, a)]
        return float(sub[np.triu_indices(len(a), 1)].mean())
    return float(D[np.ix_(a, np.asarray(b))].mean())
