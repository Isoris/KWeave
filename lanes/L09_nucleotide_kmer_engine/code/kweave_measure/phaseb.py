"""WL58 phase B1-B3 functions (checkpoint 2). All judgements keep the A.1 tail safeguard (disjoint halves, sizes up to
floor(N / 2), three successive sizes) and the v4 bootstrap rule (multiplicities per original unit, halves drawn among the
units of positive multiplicity). Agreement of halves of the observed units is internal reproducibility, not recovery of
the population.

B1  family_split: family representation with families as units, fish redrawn inside each family per split;
    variance_components: one-way random effects (method of moments); within_family_agreement; reference_surface.
B2  config distances, tolerance calibration from measurement noise, label-free neighbour coverage, components.
B3  incidence at a resolution, rarefaction coverage, paired bootstrap of two resolutions."""
from __future__ import annotations

import math

import numpy as np

from . import sufficiency as S
from . import sufficiency2 as S2
from . import sufficiency3 as S3

Z = 1.959964


# ---------------------------------------------------------------------------------------------- generic weighted split of values
def weighted_value_ok(vals, w, orders, cfg):
    """vals (R, N, O): value of unit u for object o in split r (dosage scale). w (N) multiplicities of the units (ones =
    no bootstrap). orders (R, N): unit order of each split; A = first n, B = next n. Returns (sizes, share_split (sizes,
    O), share_step (sizes, O), ok (sizes, O)). Units of weight 0 must come last in `orders` (S3._orders_positive_first);
    sizes beyond floor(D / 2) are not to be used by the caller."""
    R, N, O = vals.shape
    idx = orders[:, :, None]
    xs = np.take_along_axis(vals, np.broadcast_to(idx, (R, N, O)), axis=1)
    ws = w[orders][:, :, None]
    cw = np.cumsum(ws, 1)
    cx = np.cumsum(ws * xs, 1)
    share = cfg["share_of_resamples_min"]
    sizes = S2.informative_sizes(N)
    s1 = np.zeros((len(sizes), O))
    s2 = np.zeros((len(sizes), O))
    for i, n in enumerate(sizes):
        WA, WB, WP = cw[:, n - 1], cw[:, 2 * n - 1] - cw[:, n - 1], cw[:, n - 2]
        valid = (WA > 0) & (WB > 0) & (WP > 0) & (ws[:, n - 1] > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            mA = cx[:, n - 1] / WA
            mB = (cx[:, 2 * n - 1] - cx[:, n - 1]) / WB
            pooled = cx[:, 2 * n - 1] / cw[:, 2 * n - 1]
            prev = cx[:, n - 2] / WP
            d = np.abs(mA - mB)
            step = np.abs(mA - prev)
            tol = np.where(np.abs(pooled) < cfg["low_dosage_cut"], cfg["ci_halfwidth_abs_target_low_dosage"], cfg["ci_halfwidth_rel_target"] * np.abs(pooled))
            step_ok = np.where(np.abs(prev) < cfg["low_dosage_cut"], step <= cfg["mean_change_abs_tolerance_low_dosage"], step <= cfg["mean_change_rel_tolerance"] * np.abs(prev))
            a = valid & (d <= tol + 1e-12)
            b = valid & step_ok
        nv = max(int(valid[:, 0].sum()), 1)
        s1[i] = a.sum(0) / nv
        s2[i] = b.sum(0) / nv
    return sizes, s1, s2, (s1 >= share) & (s2 >= share)


def near_constant_cols(X, nc_cfg):
    return np.array([S3.near_constant(X[:, j], nc_cfg)[0] for j in range(X.shape[1])])


# ---------------------------------------------------------------------------------------------- B1
def family_means_draw(X, fam_rows, m, rng, R):
    """(R, F, O): mean of m fish drawn without replacement inside each family (fam_rows: list of row-index arrays)."""
    out = np.empty((R, len(fam_rows), X.shape[1]))
    for j, rows in enumerate(fam_rows):
        pick = np.argsort(rng.random((R, len(rows))), axis=1)[:, :m]
        out[:, j] = X[rows[pick]].mean(1)
    return out


def variance_components(X, fam_rows):
    """One-way random effects, method of moments (unbalanced). Returns sigma2_between (floored at 0), sigma2_within,
    ICC, df_between, df_within per object."""
    k = len(fam_rows)
    n = np.array([len(r) for r in fam_rows], float)
    N = n.sum()
    gm = np.concatenate([X[r] for r in fam_rows]).mean(0)
    fm = np.array([X[r].mean(0) for r in fam_rows])
    ssb = (n[:, None] * (fm - gm) ** 2).sum(0)
    ssw = sum(((X[r] - X[r].mean(0)) ** 2).sum(0) for r in fam_rows)
    dfb, dfw = k - 1, int(N - k)
    msb = ssb / dfb if dfb > 0 else np.full(X.shape[1], np.nan)
    msw = ssw / dfw if dfw > 0 else np.full(X.shape[1], np.nan)
    n0 = (N - (n ** 2).sum() / N) / (k - 1) if k > 1 else float("nan")
    s2b = np.maximum((msb - msw) / n0, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        icc = np.where(s2b + msw > 0, s2b / (s2b + msw), np.nan)
    return dict(sigma2_between=s2b, sigma2_within=msw, icc=icc, df_between=dfb, df_within=dfw, n0=n0)


def tol_at(v, cfg):
    v = np.asarray(v, float)
    return np.where(np.abs(v) < cfg["low_dosage_cut"], cfg["ci_halfwidth_abs_target_low_dosage"], cfg["ci_halfwidth_rel_target"] * np.abs(v))


def family_split(X, fam_rows, m, rng, rng_boot, cfg, nc, n_splits=200, n_boot=None):
    """Family representation at m fish per family: disjoint halves of f families. fam_rows must hold only families
    with >= m fish. nc: near_constant flags of the objects (continuous targets). Returns dict: sizes, share_split,
    share_step, ok (sizes, O), status (O), minimum_families (O), reason (O), range columns, model values."""
    Fm, O = len(fam_rows), X.shape[1]
    k = cfg["k_successive_increments"]
    sizes = S2.informative_sizes(Fm)
    res = dict(n_families=Fm, sizes=sizes, largest_informative_f=sizes[-1] if sizes else 0)
    ref = np.array([X[r].mean(0) for r in fam_rows]).mean(0)
    vc = variance_components(X, fam_rows)
    res.update(reference_W_family=ref, vc=vc)
    if len(sizes) < k:
        res.update(status=np.array(["NON_IDENTIFIABLE"] * O), minimum_families=np.full(O, np.nan), model_value=np.full(O, np.nan),
                   reason=np.array([f"{Fm} families hold >= {m} fish: only {len(sizes)} disjoint family-half size(s) (fewer than {k}); family-level sufficiency cannot be "
                                    "judged and no value is written"] * O),
                   range_text=np.array(["not computed"] * O), boot_share=np.full(O, np.nan), n_assessable=0, ok=np.zeros((len(sizes), O), bool),
                   share_split=np.zeros((len(sizes), O)), share_step=np.zeros((len(sizes), O)))
        return res
    vals = family_means_draw(X, fam_rows, m, rng, n_splits)
    orders = np.argsort(rng.random((n_splits, Fm)), axis=1)
    _, s1, s2, ok = weighted_value_ok(vals, np.ones(Fm), orders, cfg)
    rs = cfg["range_of_sufficient_sizes"]
    nb = rs["bootstrap_replicates"] if n_boot is None else n_boot
    mins = np.full((nb, O), np.nan)
    assess = np.zeros(nb, bool)
    for b in range(nb):
        w = S3._weights(rng_boot, 1, Fm)[0]
        D = int((w > 0).sum())
        m_ok = sum(1 for f in sizes if f <= D // 2)
        if m_ok < k:
            continue
        assess[b] = True
        Rb = rs["split_resamples_per_replicate"]
        vb = family_means_draw(X, fam_rows, m, rng_boot, Rb)
        ob = S3._orders_positive_first(rng_boot, w, Rb)
        okb = weighted_value_ok(vb, w, ob, cfg)[3]
        for j in range(O):
            i = S.first_sustained(list(okb[:m_ok, j]), k)
            if i is not None:
                mins[b, j] = sizes[i]
    na = int(assess.sum())
    tol = tol_at(ref, cfg)
    need = np.ceil(2.0 * (Z / tol) ** 2 * (vc["sigma2_between"] + vc["sigma2_within"] / m) - 1e-9)
    status, minf, reason, rtxt, bshare, mval = [], [], [], [], [], []
    for j in range(O):
        if na:
            r = S2.range_summary([None if not np.isfinite(v) else v for v in mins[assess, j]], na)
            rtxt.append(r["sufficient_n_range_text"] + (f"; {nb - na} of {nb} replicates not assessable" if na < nb else ""))
            bshare.append(r["bootstrap_share_stabilized"])
        else:
            rtxt.append("not computed: no assessable bootstrap replicate")
            bshare.append(float("nan"))
        if nc[j]:
            status.append("NON_IDENTIFIABLE"); minf.append(np.nan); mval.append(np.nan)
            reason.append("technical: near-constant input (B0 rule)")
            continue
        i = S.first_sustained(list(ok[:, j]), k)
        if i is not None:
            status.append("STABLE_MEASUREMENT"); minf.append(sizes[i]); mval.append(np.nan)
            reason.append(f"two disjoint sets of f families ({m} fish each) agree within the tolerance, sustained from f = {sizes[i]} to {sizes[-1]} families per half")
            continue
        nd = int(need[j]) if np.isfinite(need[j]) else None
        if nd is not None and nd > cfg["extrapolation_factor"] * Fm:
            nd = None
        st, tx = S2.model_status(nd, Fm, sizes[-1], cfg["extrapolation_factor"], f"variance-component model, {m} fish per family")
        status.append(st); minf.append(np.nan); mval.append(nd if nd is not None else np.nan)
        reason.append(tx.replace("per disjoint half", "families per disjoint half"))
    res.update(share_split=s1, share_step=s2, ok=ok, status=np.array(status), minimum_families=np.array(minf, float), reason=np.array(reason),
               range_text=np.array(rtxt), boot_share=np.array(bshare, float), n_assessable=na, model_value=np.array(mval, float), model_need_raw=need)
    return res


def within_family_agreement(X, fam_rows, m, rng, cfg, n_splits=200):
    """m fish per family against m OTHER fish of the same families (families with >= 2m fish). Share of splits within
    tolerance per object, number of families used."""
    use = [r for r in fam_rows if len(r) >= 2 * m]
    if len(use) < 2:
        return len(use), np.full(X.shape[1], np.nan)
    A = np.zeros((n_splits, X.shape[1]))
    Bm = np.zeros((n_splits, X.shape[1]))
    for rows in use:
        pick = np.argsort(rng.random((n_splits, len(rows))), axis=1)
        A += X[rows[pick[:, :m]]].mean(1)
        Bm += X[rows[pick[:, m:2 * m]]].mean(1)
    A /= len(use)
    Bm /= len(use)
    tol = tol_at((A + Bm) / 2.0, cfg)
    return len(use), (np.abs(A - Bm) <= tol + 1e-12).mean(0)


def reference_surface_cell(X, fam_rows, f, m, rng, cfg, refs, n_draws=200):
    """f families x m fish; share of draws within tolerance of each reference (dict name -> vector). Per object."""
    Fm = len(fam_rows)
    vals = family_means_draw(X, fam_rows, m, rng, n_draws)
    pick = np.argsort(rng.random((n_draws, Fm)), axis=1)[:, :f]
    est = np.take_along_axis(vals, pick[:, :, None], axis=1).mean(1)
    return {k: (np.abs(est - v) <= tol_at(v, cfg) + 1e-12).mean(0) for k, v in refs.items()}


def n_distinct_family_designs(sizes_of_families, f, m):
    """Number of distinct samples of f families x m fish (elementary symmetric polynomial of the per-family counts)."""
    c = [math.comb(n, m) for n in sizes_of_families if n >= m]
    e = [1] + [0] * f
    for x in c:
        for j in range(f, 0, -1):
            e[j] += e[j - 1] * x
    return e[f]


# ---------------------------------------------------------------------------------------------- B2
def config_distance(X):
    """Mean absolute difference of the dosage vectors of two units over the columns (N x N)."""
    return np.abs(X[:, None, :] - X[None, :, :]).mean(2)


def tau_region_bootstrap(X, lo, hi, rng, n_pairs=200, q=95):
    """Distance between two simulated redraws of the SAME unit; sd from the region-bootstrap interval. Returns (tau,
    per-unit median distance)."""
    sd = (hi - lo) / (2.0 * Z)
    sd = np.where(np.isfinite(sd), np.maximum(sd, 0.0), 0.0)
    a = np.maximum(X[None] + rng.normal(size=(n_pairs,) + X.shape) * sd[None], 0.0)
    b = np.maximum(X[None] + rng.normal(size=(n_pairs,) + X.shape) * sd[None], 0.0)
    d = np.abs(a - b).mean(2)
    return float(np.percentile(d, q)), np.median(d, axis=0)


def tau_read_policy(X, alts, q=95):
    """Distance between the vector of a unit and its vector under another read policy (list of matrices; NaN columns
    are left out pairwise). Returns (tau, n distances)."""
    ds = []
    for A in alts:
        ok = np.isfinite(A).all(0) & np.isfinite(X).all(0)
        if ok.sum() == 0:
            continue
        ds.append(np.abs(X[:, ok] - A[:, ok]).mean(1))
    if not ds:
        return float("nan"), 0
    d = np.concatenate(ds)
    return float(np.percentile(d, q)), len(d)


def components(D, tau):
    """Connected components of the graph d <= tau (single linkage). Returns labels (N)."""
    N = D.shape[0]
    lab = -np.ones(N, int)
    c = 0
    for i in range(N):
        if lab[i] >= 0:
            continue
        stack = [i]
        lab[i] = c
        while stack:
            u = stack.pop()
            for v in np.where((D[u] <= tau) & (lab < 0))[0]:
                lab[v] = c
                stack.append(v)
        c += 1
    return lab


def _neighbour_cov(D, tau, orders, groups, w):
    """Mean coverage per informative size. orders (R, U) of the U units; groups: list of fish-index arrays per unit; w (U).
    Coverage of a split = weighted share of the fish of B with a fish of A (positive weight) within tau."""
    U = orders.shape[1]
    near = D <= tau
    out = []
    for n in S2.informative_sizes(U):
        cov = []
        for r in range(orders.shape[0]):
            ua, ub = orders[r, :n], orders[r, n:2 * n]
            if (w[ua] <= 0).any() or (w[ub] <= 0).any():
                continue
            fa = np.concatenate([groups[u] for u in ua])
            num = den = 0.0
            for u in ub:
                fb = groups[u]
                num += w[u] * near[np.ix_(fb, fa)].any(1).sum()
                den += w[u] * len(fb)
            cov.append(num / den)
        out.append(float(np.mean(cov)) if cov else float("nan"))
    return out


def neighbour_coverage(D, tau, groups, rng, rng_boot, cfg, cov_min, n_splits=200, n_boot=None, unit_name="fish"):
    """Label-free tolerance-based accumulation. groups: fish-index arrays per unit (fish as units: one fish each)."""
    U = len(groups)
    k = cfg["k_successive_increments"]
    sizes = S2.informative_sizes(U)
    summ = dict(n_units=U, unit=unit_name, largest_informative_n=sizes[-1] if sizes else 0, n_informative_sizes=len(sizes))
    if len(sizes) < k:
        summ.update(status="NON_IDENTIFIABLE", minimum_units=np.nan, minimum_units_text="not estimable",
                    reason=f"only {len(sizes)} disjoint split size(s) exist with {U} {unit_name} units (fewer than {k}): no judgement and no value", sufficient_n_range_text="not computed")
        return [], summ
    cov = _neighbour_cov(D, tau, S.nested_orders(rng, U, n_splits), groups, np.ones(U))
    ok = [bool(np.isfinite(c) and c >= cov_min) for c in cov]
    rows = [dict(n_units=n, unit=unit_name, split_neighbour_coverage_mean=round(c, 4), criteria_met_at_n=o, n_splits=n_splits) for n, c, o in zip(sizes, cov, ok)]
    i = S.first_sustained(ok, k)
    rs = cfg["range_of_sufficient_sizes"]
    nb = rs["bootstrap_replicates"] if n_boot is None else n_boot
    mins = []
    for _ in range(nb):
        w = S3._weights(rng_boot, 1, U)[0]
        Dn = int((w > 0).sum())
        m_ok = sum(1 for n in sizes if n <= Dn // 2)
        if m_ok < k:
            mins.append("NA")
            continue
        cb = _neighbour_cov(D, tau, S3._orders_positive_first(rng_boot, w, rs["split_resamples_per_replicate"]), groups, w)
        j = S.first_sustained([bool(np.isfinite(c) and c >= cov_min) for c in cb[:m_ok]], k)
        mins.append(sizes[j] if j is not None else None)
    summ.update(S3._range(mins, nb))
    summ["coverage_at_largest_informative_n"] = round(cov[-1], 4)
    if i is not None:
        summ.update(status="STABLE_MEASUREMENT", minimum_units=sizes[i], minimum_units_text=str(sizes[i]),
                    reason=f"mean neighbour coverage >= {cov_min} sustained from {sizes[i]} to {sizes[-1]} {unit_name} units per disjoint half")
    else:
        summ.update(status="INSUFFICIENT_SAMPLING", minimum_units=np.nan, minimum_units_text=f"> {sizes[-1]} per disjoint half",
                    reason=f"mean neighbour coverage < {cov_min} or not sustained over {k} successive sizes up to {sizes[-1]} {unit_name} units per half (coverage there {cov[-1]:.3f}); "
                           "the model value is in the component rows")
    return rows, summ


# ---------------------------------------------------------------------------------------------- B3
def group_incidence(rep, member):
    """rep (N fish, C copies) bool; member (C, G) bool copy-in-group. Group represented when >= 1 member copy is."""
    return (rep[:, :, None] & member[None, :, :]).any(1)


def pattern_incidence(I):
    """One-hot incidence of the distinct row patterns of I."""
    keys = ["".join("1" if v else "0" for v in row) for row in I]
    u = sorted(set(keys))
    return np.array([[k == x for x in u] for k in keys]), u


def rarefied_share_seen(I, w, ns):
    """Expected share of the items of the (weighted) sample seen in n units drawn without replacement among the units
    of positive weight, for n in ns (exact hypergeometric rarefaction on the D distinct units). NaN when n > D or no
    item is seen."""
    J = I[w > 0]
    D = J.shape[0]
    Y = J.sum(0)
    Y = Y[Y > 0]
    out = []
    for n in ns:
        if n > D or len(Y) == 0:
            out.append(float("nan"))
            continue
        den = math.comb(D, n)
        out.append(float(np.mean([1.0 - math.comb(D - int(y), n) / den for y in Y])))
    return out


def paired_bootstrap_coverage(Ia, Ib, rng, ns, n_boot=200):
    """Same multiplicities for both incidence matrices (same fish). Returns per n: point values (all fish), and the
    percentile interval of (missing share of a) - (missing share of b)."""
    N = Ia.shape[0]
    pa = rarefied_share_seen(Ia, np.ones(N), ns)
    pb = rarefied_share_seen(Ib, np.ones(N), ns)
    diffs = []
    for _ in range(n_boot):
        w = S3._weights(rng, 1, N)[0]
        a = rarefied_share_seen(Ia, w, ns)
        b = rarefied_share_seen(Ib, w, ns)
        diffs.append([(1 - x) - (1 - y) for x, y in zip(a, b)])
    diffs = np.array(diffs, float)
    out = []
    for j, n in enumerate(ns):
        d = diffs[:, j][np.isfinite(diffs[:, j])]
        out.append(dict(n_fish=n, share_seen_a=pa[j], share_seen_b=pb[j], missing_a_minus_missing_b=(1 - pa[j]) - (1 - pb[j]),
                        lo=float(np.percentile(d, 2.5)) if len(d) else float("nan"), hi=float(np.percentile(d, 97.5)) if len(d) else float("nan"),
                        share_of_replicates_a_missing_more=float((d > 1e-12).mean()) if len(d) else float("nan"),
                        share_of_replicates_equal=float((np.abs(d) <= 1e-12).mean()) if len(d) else float("nan"), n_replicates=len(d)))
    return out
