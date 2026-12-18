"""WL58 phase B3.3: empirical sampling sufficiency (ESTIMATION objective, primary).

Repeated subsampling without replacement at n = 5, 10, ... below N, then N. A grid step is stable when at least the
frozen share of the draws lies within the tolerance of the full-sample value (and, for item coverage, the common
items are recovered). Conclusion: 'stabilises at about n fish under the tested design' = first step of a stable run
that holds through N and begins at the third-last grid step or earlier; otherwise 'still changing at N'.

Nestedness: a subsample of n fish shares n / N of its fish with the full sample; the step n = N is stable by
construction. share_shared and the finite-population factor are reported at every n.

Split-half (two disjoint cohorts) is the REPRODUCTION objective and stays secondary; model extrapolation is an
optional information column and never a status."""
from __future__ import annotations

import math

import numpy as np

Z = 1.959964
CONCL_NOT = "still changing at N: sampling insufficient to show stabilisation"


def grid(N, step=5):
    g = list(range(step, N, step))
    return g + [N]


def draw_random(rng, N, n, R):
    """(R, n) index arrays: simple random subsamples without replacement."""
    return np.argsort(rng.random((R, N)), axis=1)[:, :n]


def draw_balanced(rng, fam_rows, n, R):
    """(R, n): fish drawn evenly across families. Within each family the fish get a random order; all fish are sorted
    by their within-family position (random ties); the first n are taken."""
    N = sum(len(r) for r in fam_rows)
    pos = np.empty((R, N))
    for rows in fam_rows:
        pos[:, rows] = np.argsort(np.argsort(rng.random((R, len(rows))), axis=1), axis=1)
    return np.argsort(pos + rng.random((R, N)) * 0.999, axis=1)[:, :n]


def tol_value(full, cfg):
    full = np.asarray(full, float)
    return np.where(np.abs(full) < cfg["low_dosage_cut"], cfg["mean_change_abs_tolerance_low_dosage"], cfg["mean_change_rel_tolerance"] * np.abs(full))


def tol_count(full, cfg):
    return cfg["mean_change_rel_tolerance"] * np.abs(np.asarray(full, float))


def step_stats(vals, full, tol):
    """vals (R, O); full, tol (O). Returns dict of (O) arrays."""
    dev = vals - full[None, :]
    return dict(median=np.median(vals, 0), p2_5=np.percentile(vals, 2.5, axis=0), p97_5=np.percentile(vals, 97.5, axis=0), median_deviation=np.median(dev, 0),
                sd_deviation=dev.std(0), share_within=(np.abs(dev) <= tol[None, :] + 1e-12).mean(0))


def stable_run(ok, k=3):
    """ok: one bool per grid step, the last step being n = N (True by construction). Returns (index of the first step
    of the run that holds through N, or None; True when it begins at step <= len - k, i.e. N minus (k - 1) steps;
    True when it begins at step <= len - k - 1, i.e. k steps below N)."""
    ok = list(map(bool, ok))
    L = len(ok)
    i = L
    while i > 0 and ok[i - 1]:
        i -= 1
    if i == L:
        return None, False, False
    return i, i <= L - k, i <= L - k - 1


def conclude(ok, g, k=3):
    """Status and text of one measurement from the per-step flags."""
    i, good, strict = stable_run(ok, k)
    if good:
        return dict(status="STABLE_MEASUREMENT", stabilises_at_n=g[i], conclusion=f"stabilises at about {g[i]} fish under the tested design",
                    status_three_steps_below_N="STABLE_MEASUREMENT" if strict else "INSUFFICIENT_SAMPLING", first_step_of_final_stable_run=g[i])
    return dict(status="INSUFFICIENT_SAMPLING", stabilises_at_n=np.nan, conclusion=CONCL_NOT, status_three_steps_below_N="INSUFFICIENT_SAMPLING",
                first_step_of_final_stable_run=g[i] if i is not None else np.nan)


def judge(vals_by_n, full, tol, g, share_min=0.95, k=3, extra_ok=None):
    """vals_by_n: list over the grid of (R, O) arrays (the last one may be a single row = the full sample).
    extra_ok: optional list over the grid of (O) bool arrays (further criterion, e.g. common-item recovery).
    Returns (per-step list of stats dicts, list over objects of conclusion dicts)."""
    full, tol = np.atleast_1d(np.asarray(full, float)), np.atleast_1d(np.asarray(tol, float))
    N = g[-1]
    steps = []
    for j, (n, v) in enumerate(zip(g, vals_by_n)):
        s = step_stats(np.asarray(v, float).reshape(-1, len(full)), full, tol)
        ok = s["share_within"] >= share_min - 1e-12
        if extra_ok is not None:
            ok = ok & np.asarray(extra_ok[j], bool)
        s.update(n=n, ok=ok, share_of_fish_shared_with_the_full_sample=n / N, finite_population_factor=math.sqrt((N - n) / (N - 1)) if N > 1 else 0.0,
                 stable_by_construction=(n == N))
        steps.append(s)
    out = [conclude([s["ok"][o] for s in steps], g, k) for o in range(len(full))]
    return steps, out


def extrapolate_value(steps, tol, N, r2_min=0.90, min_steps=4):
    """Optional model column for value-type measurements. Per object: (credible, s, R2, n_model, text)."""
    use = [s for s in steps if s["n"] < N]
    x = np.array([math.sqrt(1.0 / s["n"] - 1.0 / N) for s in use])
    Y = np.array([s["sd_deviation"] for s in use])            # (steps, O)
    med = np.array([np.abs(s["median_deviation"]) for s in use])
    out = []
    for o in range(Y.shape[1]):
        y = Y[:, o]
        if len(use) < min_steps or not np.isfinite(y).all() or y.max() <= 0:
            out.append((False, np.nan, np.nan, np.nan, "not computed: too few grid steps or no spread"))
            continue
        s_ = float((x * y).sum() / (x * x).sum())
        ss_res, ss_tot = float(((y - s_ * x) ** 2).sum()), float(((y - y.mean()) ** 2).sum())
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        cred = bool(np.isfinite(r2) and r2 >= r2_min and (med[:, o] <= tol[o] / 2 + 1e-12).all())
        nm = math.ceil((Z * s_ / tol[o]) ** 2 - 1e-9) if tol[o] > 0 else np.nan
        out.append((cred, s_, r2, nm if cred else np.nan,
                    (f"model extrapolation, not observed: about {nm} fish for a new sample of an unbounded population to lie within the tolerance in 95 % of samples (fit R2 {r2:.3f})" if cred
                     else f"not computed: the observed curve does not support a credible fit (R2 {r2:.3f}; criterion R2 >= {r2_min} and |median deviation| <= half the tolerance)")))
    return out


# ---------------------------------------------------------------------------------------------- estimators on draws
def est_mean(X, idx):
    """(R, O) mean of the drawn fish."""
    return X[idx].mean(1)


def est_items_seen(I, idx):
    """(R, 1) number of items seen in the drawn fish."""
    return I[idx].any(1).sum(1)[:, None].astype(float)


def common_items(I, common_min_share):
    need = max(2, math.ceil(common_min_share * I.shape[0]))
    return I.sum(0) >= need


def est_recovery(I, idx, common):
    """(R,) share of the common items seen; NaN when there is no common item."""
    if not common.any():
        return np.full(idx.shape[0], np.nan)
    return I[idx][:, :, common].any(1).mean(1)


def codes(keys):
    """Integer code per distinct key."""
    u = {k: i for i, k in enumerate(dict.fromkeys(keys))}
    return np.array([u[k] for k in keys])


def est_distinct(code, idx):
    """(R, 1) number of distinct codes among the drawn fish."""
    s = np.sort(code[idx], axis=1)
    return (1 + (np.diff(s, axis=1) != 0).sum(1))[:, None].astype(float)


def n_components(near):
    """Connected components of a boolean adjacency (n, n)."""
    n = near.shape[0]
    lab = -np.ones(n, int)
    c = 0
    for i in range(n):
        if lab[i] >= 0:
            continue
        stack = [i]
        lab[i] = c
        while stack:
            u = stack.pop()
            for v in np.where(near[u] & (lab < 0))[0]:
                lab[v] = c
                stack.append(v)
        c += 1
    return c


def est_tolerance_classes(D, tau, idx):
    """(R, 1) tolerance classes among the drawn fish only (label-free: no class of the full cohort is used)."""
    near = D <= tau
    return np.array([[n_components(near[np.ix_(r, r)])] for r in idx], float)


def est_neighbour_share(D, tau, idx):
    """(R, 1) share of the drawn fish with ANOTHER drawn fish within tau."""
    near = (D <= tau) & ~np.eye(D.shape[0], dtype=bool)
    return near[idx[:, :, None], idx[:, None, :]].any(2).mean(1)[:, None]


def curve(est, N, g, draws, R):
    """est(idx) -> (R, O); draws(n, R) -> idx. The step n = N is the full sample (one row)."""
    out = []
    for n in g:
        idx = np.arange(N)[None, :] if n == N else draws(n, R)
        out.append(est(idx))
    return out


# ---------------------------------------------------------------------------------------------- family contribution
def cell_sd(X, fam_rows, f, m, rng, R=400):
    """sd over R draws of the mean of f families x m fish (families with >= m fish). (O)."""
    use = [r for r in fam_rows if len(r) >= m]
    F_ = len(use)
    fm = np.empty((R, F_, X.shape[1]))
    for j, rows in enumerate(use):
        pick = np.argsort(rng.random((R, len(rows))), axis=1)[:, :m]
        fm[:, j] = X[rows[pick]].mean(1)
    sel = np.argsort(rng.random((R, F_)), axis=1)[:, :f]
    return np.take_along_axis(fm, sel[:, :, None], axis=1).mean(1).std(0)


def expected_ratio_fish(icc):
    """sd ratio when the fish per family double at fixed families, without finite-population effect."""
    icc = np.asarray(icc, float)
    return np.sqrt(1.0 - (1.0 - icc) / 2.0)


def split_half_share(X, rng, cfg, R=200):
    """REPRODUCTION objective (secondary): share of disjoint splits at floor(N / 2) with |mean(A) - mean(B)| within the
    frozen split tolerance. (O)."""
    N = X.shape[0]
    h = N // 2
    o = np.argsort(rng.random((R, N)), axis=1)
    a, b = X[o[:, :h]].mean(1), X[o[:, h:2 * h]].mean(1)
    pooled = (a + b) / 2.0
    tol = np.where(np.abs(pooled) < cfg["low_dosage_cut"], cfg["ci_halfwidth_abs_target_low_dosage"], cfg["ci_halfwidth_rel_target"] * np.abs(pooled))
    return (np.abs(a - b) <= tol + 1e-12).mean(0)
