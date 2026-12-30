"""Cohort audit of one estimate across settings (port of lane WL38 / L31 s1_s5 sections 2-3 and s6_s7 PAV, 1 Dec 2026).

Nothing here names a family or a fish: the estimate is a long table (sample, setting, estimate); the settings are the
read / mapping policies, control sets or estimators the user ran (every one reported side by side).

    agreement         Spearman and Pearson between settings; ICC(A,1) absolute agreement and ICC(C,1) consistency
                      (McGraw & Wong 1996, two-way, one estimate per cell) with the variance shares; per sample the
                      spread over settings (median, range, CV, rank range)
    bland_altman      every setting against the primary: bias, limits of agreement (absolute and in %), slope of the
                      difference on the mean (proportional bias)
    mixture           1D Gaussian mixtures k = 1..3, unequal and equal variances, BIC (EM1D of the lane, unchanged);
                      membership per sample with the bootstrap stability over samples; persistence of the k = 2 split over
                      the settings; NEG- / POS- parametric calibration of the BIC choice (unimodal normal, unimodal
                      lognormal; two modes as fitted, separation halved), each cell judged alone
    pav_state         presence / absence state of one unit from region ratios (lane rule): supported presence (lower
                      bound > cut), supported absence (upper bound < cut, >= min_regions regions under the cut and the
                      ratio under the cut), ambiguous, insufficient markers (< min_regions regions)
    false_absence     calibration of pav_state per sample on its own control words: pseudo-units of n regions drawn
                      from single-copy control words (POS- dosage 1), the same thinned to half (POS- synthetic half
                      dosage) and NEG- absent words; share called absent / present / ambiguous
A mixture with k = 2 chosen by BIC is a pattern in the estimates, not a genotype class; the calibration says how often
BIC picks k >= 2 on unimodal data of the same size. Association with inversions / CC classes belongs to ScanWeave.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CUT = 0.25              # lane PRESENCE_CUT (engine presence_cut; a PROPOSAL as a state boundary, lane note)
MIN_REGIONS = 3


# ------------------------------------------------------------------------------------------------ agreement
def icc(X):
    """Two-way (sample x setting), one estimate per cell: ICC(A,1), ICC(C,1) and variance shares (lane code, unchanged)."""
    X = np.asarray(X, float)
    n, k = X.shape
    gm = X.mean()
    ssr = k * ((X.mean(1) - gm) ** 2).sum()
    ssc = n * ((X.mean(0) - gm) ** 2).sum()
    sst = ((X - gm) ** 2).sum()
    sse = sst - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    icc_a = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    icc_c = (msr - mse) / (msr + (k - 1) * mse)
    vf = max((msr - mse) / k, 0)
    vm = max((msc - mse) / n, 0)
    tot = vf + vm + mse
    return dict(icc_A1=icc_a, icc_C1=icc_c, var_sample=vf, var_setting=vm, var_resid=mse,
                share_sample=vf / tot if tot else np.nan, share_setting=vm / tot if tot else np.nan,
                share_resid=mse / tot if tot else np.nan)


def bland_altman(a, b):
    """b against a (lane code; the slope p value of scipy is replaced by the slope alone: no test here)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    m = (a + b) / 2
    ok = (a > 0) & (b > 0)
    lr = np.log(b[ok] / a[ok])
    slope = np.polyfit(m, d, 1)[0] if len(d) >= 3 and np.std(m) > 0 else np.nan
    return dict(n=len(d), bias=d.mean(), sd=d.std(ddof=1), loa_lo=d.mean() - 1.96 * d.std(ddof=1), loa_hi=d.mean() + 1.96 * d.std(ddof=1),
                bias_pct=100 * (np.exp(lr.mean()) - 1) if len(lr) > 1 else np.nan,
                loa_pct_lo=100 * (np.exp(lr.mean() - 1.96 * lr.std(ddof=1)) - 1) if len(lr) > 1 else np.nan,
                loa_pct_hi=100 * (np.exp(lr.mean() + 1.96 * lr.std(ddof=1)) - 1) if len(lr) > 1 else np.nan,
                n_log_ratio=int(ok.sum()), slope_diff_on_mean=slope)


def agreement(M: pd.DataFrame, primary):
    """M: samples x settings (complete rows). Returns (spearman, pearson, icc dict, per-sample spread, Bland-Altman rows)."""
    S, P = M.corr(method="spearman"), M.corr(method="pearson")
    R = M.rank(axis=0)
    prof = pd.DataFrame(dict(sample=M.index, primary=M[primary].values, median_settings=M.median(1).values,
                             min_settings=M.min(1).values, max_settings=M.max(1).values,
                             range_settings=(M.max(1) - M.min(1)).values,
                             cv_settings_pct=(100 * M.std(1, ddof=1) / M.mean(1)).values,
                             rank_primary=R[primary].values, rank_range=(R.max(1) - R.min(1)).values))
    ba = [dict(setting=c, against=primary, **bland_altman(M[primary].values, M[c].values)) for c in M.columns if c != primary]
    return S, P, icc(M.values), prof, pd.DataFrame(ba)


# ------------------------------------------------------------------------------------------------ mixture (EM1D, lane)
class EM1D:
    """1D Gaussian mixture by EM, 'full' (unequal variances) or 'tied' (equal variance); lane code, unchanged."""

    def __init__(self, k, cov="full", n_init=10, seed=20261201, reg=1e-4, iters=500, tol=1e-8):
        self.k, self.cov, self.n_init, self.seed, self.reg, self.iters, self.tol = k, cov, n_init, seed, reg, iters, tol

    def _logp(self, x, mu, var, w):
        return (np.log(w)[None, :] - 0.5 * np.log(2 * np.pi * var)[None, :] - 0.5 * (x[:, None] - mu[None, :]) ** 2 / var[None, :])

    def fit(self, X):
        x = np.asarray(X, float).ravel()
        n, k = x.size, self.k
        rng = np.random.default_rng(self.seed)
        best = None
        for it in range(self.n_init):
            if it == 0:
                mu = np.quantile(x, (np.arange(k) + 0.5) / k)
            else:
                mu = np.sort(rng.choice(x, k, replace=False)) + rng.normal(0, 1e-3, k)
            var = np.full(k, x.var() + self.reg)
            w = np.full(k, 1.0 / k)
            ll_old = -np.inf
            for _ in range(self.iters):
                lp = self._logp(x, mu, var, w)
                m = lp.max(1, keepdims=True)
                lse = m.ravel() + np.log(np.exp(lp - m).sum(1))
                r = np.exp(lp - lse[:, None])
                ll = lse.sum()
                nk = r.sum(0) + 1e-12
                w = nk / n
                mu = (r * x[:, None]).sum(0) / nk
                if self.cov == "full":
                    var = (r * (x[:, None] - mu[None, :]) ** 2).sum(0) / nk + self.reg
                else:
                    var = np.full(k, (r * (x[:, None] - mu[None, :]) ** 2).sum() / n + self.reg)
                if abs(ll - ll_old) < self.tol * max(1.0, abs(ll)):
                    break
                ll_old = ll
            lp = self._logp(x, mu, var, w)
            m = lp.max(1, keepdims=True)
            ll = float((m.ravel() + np.log(np.exp(lp - m).sum(1))).sum())
            if best is None or ll > best[0]:
                best = (ll, mu.copy(), var.copy(), w.copy())
        self.loglik_, mu, var, w = best
        self.means_, self.covariances_, self.weights_ = mu.reshape(-1, 1), var.reshape(-1, 1, 1), w
        self.n_ = n
        return self

    def n_params(self):
        return (3 * self.k - 1) if self.cov == "full" else (2 * self.k)

    def score(self, X):
        x = np.asarray(X, float).ravel()
        lp = self._logp(x, self.means_.ravel(), self.covariances_.ravel(), self.weights_)
        m = lp.max(1, keepdims=True)
        return float((m.ravel() + np.log(np.exp(lp - m).sum(1))).mean())

    def bic(self, X):
        x = np.asarray(X, float).ravel()
        return -2 * self.score(X) * x.size + self.n_params() * np.log(x.size)

    def predict_proba(self, X):
        x = np.asarray(X, float).ravel()
        lp = self._logp(x, self.means_.ravel(), self.covariances_.ravel(), self.weights_)
        m = lp.max(1, keepdims=True)
        p = np.exp(lp - m)
        return p / p.sum(1, keepdims=True)


def _fit(x, k, cov="full", seed=20261201, n_init=10):
    return EM1D(k, cov, n_init=n_init, seed=seed).fit(x)


def _ordered(g, x):
    p = g.predict_proba(x)
    o = np.argsort(g.means_.ravel())
    return p[:, o], g.means_.ravel()[o], o


def bic_set(x, cov="full", n_init=10, seed=20261201):
    return {k: _fit(x, k, cov, seed, n_init).bic(x) for k in (1, 2, 3)}


def mixture(x, samples, seed=20261201, n_boot=1000):
    """BIC table (k 1..3 x two variance models) and membership (k = 2, k = 3) with bootstrap stability over samples
    (sampling: n_boot resamples of the samples with replacement, numpy default_rng(seed + 3))."""
    x = np.asarray(x, float)
    rows = []
    for cov in ("full", "tied"):
        for k in (1, 2, 3):
            g = _fit(x, k, cov, seed)
            p, mu, o = _ordered(g, x)
            sd = np.sqrt(g.covariances_.ravel())[o]
            rows.append(dict(variance_model="unequal variances" if cov == "full" else "equal variance", k=k, bic=g.bic(x),
                             loglik=g.score(x) * len(x), means=";".join(f"{m:.4g}" for m in mu), sds=";".join(f"{s:.3g}" for s in sd),
                             weights=";".join(f"{w:.2f}" for w in g.weights_[o]),
                             mean_classification_uncertainty=float((1 - p.max(1)).mean()),
                             n_uncertainty_gt_0_1=int(((1 - p.max(1)) > 0.1).sum())))
    BT = pd.DataFrame(rows)
    BT["delta_bic_vs_best"] = BT.groupby("variance_model").bic.transform(lambda b: b - b.min())
    p2, mu2, o2 = _ordered(_fit(x, 2, "full", seed), x)
    p3, _, _ = _ordered(_fit(x, 3, "full", seed), x)
    memb = pd.DataFrame(dict(sample=samples, value=x, p_upper_k2=p2[:, 1], uncertainty_k2=1 - p2.max(1),
                             p_low_k3=p3[:, 0], p_mid_k3=p3[:, 1], p_high_k3=p3[:, 2], uncertainty_k3=1 - p3.max(1)))
    rng = np.random.default_rng(seed + 3)
    choice = {1: 0, 2: 0, 3: 0}
    pu = np.full((n_boot, len(x)), np.nan)
    for b in range(n_boot):
        xb = x[rng.integers(0, len(x), len(x))]
        if np.unique(xb).size < 4:
            continue
        bb = bic_set(xb, n_init=3, seed=seed)
        choice[min(bb, key=bb.get)] += 1
        g = _fit(xb, 2, seed=seed + b, n_init=3)
        o = np.argsort(g.means_.ravel())
        pu[b] = g.predict_proba(x)[:, o][:, 1]
    if n_boot:
        memb["boot_p_upper_median"] = np.nanmedian(pu, 0)
        share = np.nanmean(pu > 0.5, 0)
        memb["boot_share_assigned_upper"] = share
        memb["boot_assignment_stability"] = np.maximum(share, 1 - share)
    return BT, memb, choice


def persistence(M: pd.DataFrame, primary, seed=20261201):
    """The k = 2 split at every setting against the split at the primary setting (samples that change side)."""
    ref = (_ordered(_fit(M[primary].values, 2, seed=seed), M[primary].values)[0][:, 1] > 0.5).astype(int)
    rows = []
    for c in M.columns:
        xc = M[c].values.astype(float)
        bb = bic_set(xc, seed=seed)
        pc, mc, _ = _ordered(_fit(xc, 2, seed=seed), xc)
        a = (pc[:, 1] > 0.5).astype(int)
        rows.append(dict(setting=c, bic_k1=bb[1], bic_k2=bb[2], bic_k3=bb[3], best_k=min(bb, key=bb.get),
                         delta_bic_1_minus_2=bb[1] - bb[2], means_k2=f"{mc[0]:.4g};{mc[1]:.4g}", n_upper=int(a.sum()),
                         n_changed_vs_primary=int(min((a != ref).sum(), (a == ref).sum()))))
    return pd.DataFrame(rows)


def bic_calibration(x, seed=20261201, sims=1000):
    """NEG- / POS- parametric calibration of the BIC choice at the cohort's n (lane cells and rules; each cell alone).
    Sampling: `sims` simulated cohorts per cell, numpy default_rng(seed + 5)."""
    x = np.asarray(x, float)
    n = len(x)
    rng = np.random.default_rng(seed + 5)
    mu, sd = x.mean(), x.std(ddof=1)
    pos = x[x > 0]
    lmu, lsd = np.log(pos).mean(), np.log(pos).std(ddof=1)
    g2 = _fit(x, 2, seed=seed)
    o = np.argsort(g2.means_.ravel())
    w, m2, s2 = g2.weights_[o], g2.means_.ravel()[o], np.sqrt(g2.covariances_.ravel())[o]
    bb = bic_set(x, seed=seed)
    d_obs = bb[1] - bb[2]
    cells = {"NEG- unimodal normal (mean, SD of the estimates)": lambda: rng.normal(mu, sd, n),
             "NEG- unimodal right-skewed (lognormal, same log mean / SD)": lambda: np.exp(rng.normal(lmu, lsd, n)),
             "POS- two modes as fitted (k = 2 means, SDs, weights)":
                 lambda: np.where(rng.random(n) < w[1], rng.normal(m2[1], s2[1], n), rng.normal(m2[0], s2[0], n)),
             "POS- two modes, separation halved":
                 lambda: np.where(rng.random(n) < w[1], rng.normal((m2[0] + m2[1]) / 2 + (m2[1] - m2[0]) / 4, s2[1], n),
                                  rng.normal((m2[0] + m2[1]) / 2 - (m2[1] - m2[0]) / 4, s2[0], n))}
    rows = []
    for name, fn in cells.items():
        called = ge = 0
        for _ in range(sims):
            b = bic_set(fn(), n_init=3, seed=seed)
            called += int(min(b, key=b.get) >= 2)
            ge += int(b[1] - b[2] >= d_obs)
        neg = name.startswith("NEG")
        rate = called / sims
        rows.append(dict(cell=name, called_k_ge_2=called, tested=sims, rate=rate,
                         rule="NEG-: rate <= 0.05" if neg else "POS-: rate >= 0.80",
                         verdict="PASS" if (rate <= 0.05 if neg else rate >= 0.80) else "FAIL",
                         sims_with_delta_bic_ge_observed=ge, p_parametric=(1 + ge) / (sims + 1) if neg else np.nan,
                         observed_delta_bic_1_minus_2=d_obs, n=n))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ PAV (s6_s7)
def unit_stats(num, den, rng, nb=200, method="left-out"):
    """Ratio of sums over regions, region ratios, 95 % interval: one region left out at a time (left-out) or regions resampled."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    ok = den > 0
    num, den = num[ok], den[ok]
    if not num.size:
        return np.nan, np.nan, np.nan, num
    r = num.sum() / den.sum()
    rr = num / den
    if method == "left-out":
        from .estimate import left_out
        lo, hi = (float(x[0]) for x in left_out(num[None], den[None]))
    elif nb:
        idx = rng.integers(0, num.size, (nb, num.size))
        b = num[idx].sum(1) / den[idx].sum(1)
        lo, hi = np.percentile(b, [2.5, 97.5])
    else:
        lo = hi = np.nan
    return r, lo, hi, rr


def pav_state(r, lo, hi, rr, n_reg, cut=CUT, min_regions=MIN_REGIONS):
    """Lane L31 state rule (unchanged): 'supported absence' needs the upper bound, the region count AND the ratio under
    the cut; 'supported absence' means reference words not observed, never a deletion call."""
    if n_reg < min_regions:
        return "insufficient markers"
    if lo > cut:
        return "supported presence"
    if hi < cut and int((np.asarray(rr) < cut).sum()) >= min_regions and r < cut:
        return "supported absence"
    return "ambiguous"


def _state(rule, r, lo, hi, rr, nr, den_sum, cut, min_regions, min_expected_obs):
    if rule == "pav":
        return pav_state(r, lo, hi, rr, nr, cut, min_regions)
    from .estimate import state_of           # kw01 rule (WL57 / L130): presence / low / absent / ambiguous / ...
    return state_of(r, lo, hi, int((np.asarray(rr) < cut).sum()), nr, 0.5 * den_sum, min_expected_obs, cut=cut,
                    min_regions=min_regions)


ABSENT = {"pav": "supported absence", "kw01": "absent"}
PRESENT = {"pav": "supported presence", "kw01": "presence"}


def false_absence(ctl_counts, ctl_expected, ctl_group, neg_counts, neg_expected, rng, region_sizes=(3, 5, 10),
                  words_per_region=10, draws=200, nb=100, cut=CUT, min_regions=MIN_REGIONS, state_rule="pav",
                  min_expected_obs=30.0, method="left-out"):
    """Calibration of a state rule on one sample's own words (WL38 / L31 s6_s7 with the 'pav' rule; L130 s5 with the
    'kw01' rule). ctl_*: single-copy control words (count, expected depth, gene = region id); neg_*: NEG- absent words.
    Pseudo-units: n regions drawn without replacement from the control genes, `words_per_region` words per region;
    POS- half = binomial thinning 0.5. Rows per cell x n regions."""
    ctl_counts, ctl_expected, ctl_group = (np.asarray(a) for a in (ctl_counts, ctl_expected, ctl_group))
    neg_counts, neg_expected = np.asarray(neg_counts, float), np.asarray(neg_expected, float)
    genes = [np.flatnonzero(ctl_group == g) for g in pd.unique(ctl_group)]
    genes = [g for g in genes if g.size]
    rows = []
    for nr in region_sizes:
        res = {"POS- single-copy control words (dosage 1)": [], "POS- synthetic half dosage (thinned 0.5)": [], "NEG- absent words": []}
        if len(genes) < nr or neg_counts.size < nr * words_per_region:
            for name in res:
                rows.append(dict(cell=name, n_regions=nr, tested=0, called_absence=0, called_presence=0, ambiguous=0,
                                 share_called_absence=np.nan, note="not enough control genes or NEG- words for this size"))
            continue
        for _ in range(draws):
            sel = rng.choice(len(genes), nr, replace=False)
            parts = [rng.choice(genes[j], min(words_per_region, genes[j].size), replace=False) for j in sel]
            wi = np.concatenate(parts)
            reg = np.concatenate([np.full(p.size, k) for k, p in enumerate(parts)])
            x = ctl_counts[wi].astype(float)
            for name, xv in (("POS- single-copy control words (dosage 1)", x),
                             ("POS- synthetic half dosage (thinned 0.5)", rng.binomial(x.astype(np.int64), 0.5).astype(float))):
                num = np.bincount(reg, weights=xv, minlength=nr)
                den = np.bincount(reg, weights=ctl_expected[wi].astype(float), minlength=nr)
                r, lo, hi, rr = unit_stats(num, den, rng, nb, method)
                res[name].append(_state(state_rule, r, lo, hi, rr, nr, den.sum(), cut, min_regions, min_expected_obs))
            ni = rng.choice(neg_counts.size, nr * words_per_region, replace=False)
            reg = np.repeat(np.arange(nr), words_per_region)
            num = np.bincount(reg, weights=neg_counts[ni], minlength=nr)
            den = np.bincount(reg, weights=neg_expected[ni], minlength=nr)
            r, lo, hi, rr = unit_stats(num, den, rng, nb, method)
            res["NEG- absent words"].append(_state(state_rule, r, lo, hi, rr, nr, den.sum(), cut, min_regions, min_expected_obs))
        for name, st in res.items():
            st = pd.Series(st)
            rows.append(dict(cell=name, n_regions=nr, state_rule=state_rule, tested=len(st),
                             called_absence=int((st == ABSENT[state_rule]).sum()),
                             called_presence=int((st == PRESENT[state_rule]).sum()), ambiguous=int((st == "ambiguous").sum()),
                             other_states=";".join(f"{k}:{v}" for k, v in st[~st.isin([ABSENT[state_rule], PRESENT[state_rule], "ambiguous"])]
                                                   .value_counts().items()),
                             share_called_absence=float((st == ABSENT[state_rule]).mean()), note=""))
    return pd.DataFrame(rows)
