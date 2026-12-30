"""WL58 W1.1 functions (fixes J1-J3 of the W0 + W1 verify-defeat). kweave08.w1 is not edited.

J1  t-based design model: half-width = t(0.975, families in the design - 1) x model se; fish needed solved by search.
J2  family-balanced (D2) stabilisation needs 3 consecutive stable grid steps at or below the exhaustion limit.
J3  wild cluster bootstrap (Webb six-point weights, null imposed) for slopes on a fish-level predictor; size simulation
    with the dose vectors and family sizes of the data."""
from __future__ import annotations

import numpy as np
from scipy import stats

DESIGNS = ("iid_CV_based", "unrelated_fish", "random_fish_cohort_family_structure", "family_balanced_new_families_m3")
CAP = 2_000_000
WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])


def t975(df):
    return stats.t.ppf(0.975, np.maximum(np.asarray(df, float), 1.0))


def expected_distinct_families(fam_sizes, n):
    """Expected number of distinct families among n fish drawn without replacement from the cohort."""
    fam_sizes = np.asarray(fam_sizes, int)
    N = int(fam_sizes.sum())
    n = int(min(n, N))
    return float(sum(1.0 - stats.hypergeom.pmf(0, N, int(s), n) for s in fam_sizes))


def df_table_random(fam_sizes):
    """df[n] for n = 0 .. N: max(1, floor(expected distinct families at n) - 1); df[N] = G - 1."""
    N = int(np.sum(fam_sizes))
    return np.array([1] + [max(1, int(np.floor(expected_distinct_families(fam_sizes, n) + 1e-9)) - 1) for n in range(1, N + 1)])


def design_df(n, design, fam_sizes, dft=None):
    n = np.asarray(n, float)
    if design in ("iid_CV_based", "unrelated_fish"):
        return np.maximum(n - 1.0, 1.0)
    if design == "family_balanced_new_families_m3":
        return np.maximum(n / 3.0 - 1.0, 1.0)
    if design == "random_fish_cohort_family_structure":
        N = int(np.sum(fam_sizes))
        dft = df_table_random(fam_sizes) if dft is None else dft
        return dft[np.minimum(n, N).astype(int)].astype(float)
    raise ValueError(design)


def model_var(vc, S, n, design):
    n = np.asarray(n, float)
    tot, icc = vc["s2_total"], vc["icc"]
    if design == "iid_CV_based":
        return np.asarray(S, float) ** 2 / n
    if design == "unrelated_fish":
        return tot / n
    if design == "random_fish_cohort_family_structure":
        return tot * (1.0 + (n - 1.0) * vc["sum_p2"] * icc) / n
    if design == "family_balanced_new_families_m3":
        return (vc["s2_between"] + vc["s2_within"] / 3.0) / (n / 3.0)
    raise ValueError(design)


def halfwidth_model_t(vc, S, n, design, fam_sizes, dft=None):
    """Projected CI half-width at n fish under a design: t(0.975, families in the design - 1) x model se. n scalar or (O)."""
    return t975(design_df(n, design, fam_sizes, dft)) * np.sqrt(model_var(vc, S, n, design))


def fish_needed_t(vc, S, eps, fam_sizes):
    """Smallest n with the t-based projected half-width <= eps, per design (integer search; the half-width does not
    increase with n). inf = not reached at CAP fish (random fish inside the cohort's families: not reachable).
    Minimum 2 fish (6 = 2 families for the 3-fish family design)."""
    eps = np.broadcast_to(np.asarray(eps, float), np.shape(vc["s2_total"])).astype(float)
    dft = df_table_random(fam_sizes)
    out = {}
    for d in DESIGNS:
        unit = 3 if d == "family_balanced_new_families_m3" else 1

        def ok(k):
            with np.errstate(invalid="ignore"):
                return halfwidth_model_t(vc, S, k * unit, d, fam_sizes, dft) <= eps + 1e-12
        a = np.full(eps.shape, 2.0)
        b = np.full(eps.shape, float(CAP // unit))
        first = ok(a)
        reach = ok(b)
        while np.any(b - a > 1):
            mid = np.floor((a + b) / 2.0)
            g = ok(mid)
            b = np.where(g, mid, b)
            a = np.where(g, a, mid)
        res = np.where(first, 2.0, np.where(reach, b, np.inf)) * unit
        out[d] = res
    out["families_needed_m3"] = out["family_balanced_new_families_m3"] / 3.0
    return out


def bootstrap_needed_t(X, fam_rows, eps_fn, components, rng, n_boot=300):
    """Cluster bootstrap (families with replacement) of the t-based fish needed. eps_fn(mean) -> eps (O).
    Returns {design: (lo, hi)}; inf kept."""
    G = len(fam_rows)
    out = {k: [] for k in DESIGNS}
    for _ in range(n_boot):
        pick = rng.integers(0, G, G)
        rows, fr, at = [], [], 0
        for j in pick:
            rows.append(fam_rows[j])
            fr.append(np.arange(at, at + len(fam_rows[j])))
            at += len(fam_rows[j])
        Xb = X[np.concatenate(rows)]
        need = fish_needed_t(components(Xb, fr), Xb.std(0, ddof=1), eps_fn(Xb.mean(0)), [len(r) for r in fr])
        for k in out:
            out[k].append(need[k])
    res = {}
    for k, v in out.items():
        v = np.array(v, float)
        v = np.where(np.isnan(v), np.inf, v)
        res[k] = (np.percentile(v, 2.5, axis=0, method="lower"), np.percentile(v, 97.5, axis=0, method="higher"))
    return res


# ---------------------------------------------------------------------------------------------- J2
def d2_three_steps_inside(first_step, exhaustion_limit, step=5, k=3):
    """True when the k consecutive stable grid steps that begin at first_step all lie at or below the limit."""
    return bool(np.isfinite(first_step) and first_step + (k - 1) * step <= exhaustion_limit)


# ---------------------------------------------------------------------------------------------- J3
def _scores(Y, g, fam_idx, G):
    """OLS slope, CR1 se and t statistic of every column of Y on g, families as clusters. fam_idx: (n) ints."""
    gc = g - g.mean()
    sxx = float((gc ** 2).sum())
    Yc = Y - Y.mean(0)
    b = gc @ Yc / sxx
    res = Yc - gc[:, None] * b
    T = np.zeros((G, Y.shape[1]))
    np.add.at(T, fam_idx, gc[:, None] * res)
    se = np.sqrt((G / (G - 1.0)) * (T ** 2).sum(0)) / sxx
    return b, se


def wild_cluster_p(Y, g, fam_rows, rng, n_boot=1999, chunk=200):
    """Two-sided p of slope = 0 by the wild cluster bootstrap-t with the null imposed and Webb weights; clusters =
    families. Y (n fish, O); g (n) predictor; fish with non-finite g are left out. Returns dict: effect, se, t_obs,
    p_wild, p_cr1_t (CR1 with t(G - 1)), n_fish, n_families."""
    keep = np.isfinite(g)
    fr = [r[keep[r]] for r in fam_rows]
    fr = [r for r in fr if len(r)]
    rows = np.concatenate(fr)
    G = len(fr)
    fam_idx = np.concatenate([np.full(len(r), j) for j, r in enumerate(fr)])
    Yk, gk = Y[rows], g[rows].astype(float)
    O, n = Y.shape[1], len(rows)
    gc = gk - gk.mean()
    sxx = float((gc ** 2).sum())
    nan = np.full(O, np.nan)
    if sxx <= 0 or G < 3:
        return dict(effect=nan, se=nan, t_obs=nan, p_wild=nan, p_cr1_t=nan, n_fish=n, n_families=G)
    b, se = _scores(Yk, gk, fam_idx, G)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_obs = b / se
    U = Yk - Yk.mean(0)                                   # residuals under the null (intercept only)
    A = np.zeros((G, O))
    np.add.at(A, fam_idx, gc[:, None] * U)
    Us = np.zeros((G, O))
    np.add.at(Us, fam_idx, U)
    gs = np.bincount(fam_idx, gc, G)
    gss = np.bincount(fam_idx, gc ** 2, G)
    ge = np.zeros(O)
    done = 0
    while done < n_boot:
        B = min(chunk, n_boot - done)
        Wt = WEBB[rng.integers(0, 6, (B, G))]
        bs = Wt @ A / sxx                                  # (B, O)
        cs = Wt @ Us / n
        T = Wt[:, :, None] * A[None] - cs[:, None, :] * gs[None, :, None] - bs[:, None, :] * gss[None, :, None]
        ses = np.sqrt((G / (G - 1.0)) * (T ** 2).sum(1)) / sxx
        with np.errstate(divide="ignore", invalid="ignore"):
            ts = bs / ses
        ge += (np.abs(ts) >= np.abs(t_obs)[None, :] - 1e-12).sum(0)
        done += B
    p_w = np.where(np.isfinite(t_obs), (1 + ge) / (n_boot + 1), np.nan)
    p_t = 2 * stats.t.sf(np.abs(t_obs), G - 1)
    return dict(effect=b, se=se, t_obs=t_obs, p_wild=p_w, p_cr1_t=p_t, n_fish=n, n_families=G)


def simulate_null(rng, fam_rows, icc, n_sim, sd=1.0):
    """(N, n_sim) values with no dependence on any predictor: family effect + fish effect, total variance sd^2."""
    N = sum(len(r) for r in fam_rows)
    Y = rng.normal(0, np.sqrt(1 - icc) * sd, (N, n_sim))
    for r in fam_rows:
        Y[r] += rng.normal(0, np.sqrt(icc) * sd, (1, n_sim))
    return Y


def contrast_size(g, fam_rows, icc, rng, n_sim=2000, n_boot=999, alpha=0.05):
    """Rejection rate under a null slope with the given predictor vector and family sizes: CR1 + t(G - 1) and the wild
    cluster bootstrap."""
    Y = simulate_null(rng, fam_rows, icc, n_sim)
    r = wild_cluster_p(Y, g, fam_rows, rng, n_boot)
    gk = g[np.isfinite(g)]
    keep = np.isfinite(g)
    fr = [x[keep[x]] for x in fam_rows]
    fr = [x for x in fr if len(x)]
    within = sum(((g[x] - g[x].mean()) ** 2).sum() for x in fr) / ((gk - gk.mean()) ** 2).sum()
    return dict(size_cr1_t=float((r["p_cr1_t"] < alpha).mean()), size_wild_webb=float((r["p_wild"] < alpha).mean()), n_sim=n_sim, n_boot=n_boot,
                n_fish=r["n_fish"], n_families=r["n_families"], share_of_predictor_variance_within_families=float(within))


def bh(p):
    p = np.asarray(p, float)
    q = np.full(p.shape, np.nan)
    k = np.isfinite(p)
    if k.sum():
        pv = p[k]
        o = np.argsort(pv)
        m = len(pv)
        adj = np.minimum.accumulate((pv[o] * m / np.arange(1, m + 1))[::-1])[::-1]
        out = np.empty(m)
        out[o] = np.minimum(adj, 1.0)
        q[k] = out
    return q
