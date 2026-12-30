"""Variation of the dosage of copies among samples, beyond the single-copy controls (new method of KWeave, WL142, 28 Dec 2026; not a port).

0. winsorised dosage: the k - 1 most extreme samples at each end take the value of the k-th (k = --min-minor), so a difference counts only when
   at least k samples carry it. SD, excess and the family test use these values; the medians and counts use the dosages as given.
1. technical SD: linear fit of log SD on log words over the readable single-copy controls. Above a median dosage of 1 the SD is divided by the
   median, in controls and targets alike; below 1 the limit is NOT lowered (conservative: count noise falls, but its size at low dosage is not measured here).
2. excess SD = sqrt(SD^2 - technical SD^2), 0 when negative. P = rank of the residual of a target among the residuals of the controls
   (every control left in; a control that truly varies makes the test stricter). Smallest P = 1 / (controls + 1).
3. families: share of the variance between declared families (one-way, omega squared); P by permuted family labels, inside the declared
   blocks when given. A copy follows families when q <= --fdr AND its share is above that of 95 % of the controls: single-copy controls can follow
   families too (sibs prepared or sequenced together, or true variation), so the P alone is not enough. A batch effect that is stronger in a
   target than in the controls is not excluded.
4. two states: at least k samples low and at least k samples present, spread beyond the controls (P <= --fdr), and SEPARATE levels: equal steps of
   dosage (none, one, two ... copies: 2 to 5 levels) describe the samples better than one continuous distribution (normal, uniform or gamma) by a
   BIC difference of 6 or more. Low and high samples without separate levels are a graded difference. The controls go through the same rule.
Dosage says how much of the copy's own words is there. A low value can be a missing copy or a diverged one; nothing here decides which."""
from __future__ import annotations

import numpy as np

NA = "NOT_ASSESSABLE"
MIN_CONTROLS = 40


def bh(p):
    p = np.asarray(p, float)
    q = np.full(p.shape, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    if len(ok):
        o = ok[np.argsort(p[ok], kind="stable")]
        v = p[o] * len(o) / np.arange(1, len(o) + 1)
        q[o] = np.minimum(1, np.minimum.accumulate(v[::-1])[::-1])
    return q


def winsor(D, k):
    """the k - 1 lowest and highest values of every row take the k-th value; missing values stay missing"""
    if k <= 1:
        return D.copy()
    W = D.copy()
    for i, x in enumerate(D):
        v = np.sort(x[np.isfinite(x)])
        if len(v) >= 2 * k:
            W[i] = np.where(np.isfinite(x), np.clip(x, v[k - 1], v[-k]), np.nan)
    return W


def upper95(x, n):
    """one-sided 95 % upper limit of a share x / n (Clopper-Pearson)"""
    from scipy.stats import beta
    return 1.0 if x >= n else float(beta.ppf(0.95, x + 1, n - x))


def excess(D, words, control, usable):
    """D targets x samples (NaN = not measured) -> dict of arrays: sd, median, technical_sd, excess_sd, P, words_outside_controls"""
    n = np.isfinite(D).sum(1)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sd, med = np.nanstd(D, axis=1, ddof=1), np.nanmedian(D, axis=1)
    lw = np.log(np.asarray(words, float))
    c = control & usable & np.isfinite(lw) & (sd > 0)
    if c.sum() < MIN_CONTROLS:
        raise ValueError(f"{int(c.sum())} usable single-copy controls, at least {MIN_CONTROLS} needed")
    scale = np.maximum(1.0, med)
    x, y = lw[c], np.log(sd[c] / scale[c])
    b = np.polyfit(x, y, 1) if np.ptp(x) > 0 else np.array([0.0, y.mean()])
    b = b if b[0] < 0 else np.array([0.0, y.mean()])              # noise cannot grow with more words
    fit = np.polyval(b, np.clip(lw, x.min(), x.max()))            # no extrapolation beyond the controls
    res = np.sort(y - np.polyval(b, x))
    tech = np.exp(fit) * scale
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.log(sd / scale) - fit
    ge = len(res) - np.searchsorted(res, r - 1e-12, side="left")
    P = np.where(usable & np.isfinite(r), (1 + ge) / (len(res) + 1), np.where(usable & (sd == 0), 1.0, np.nan))
    ex = np.sqrt(np.maximum(0, sd ** 2 - tech ** 2))
    return dict(n=n, sd=sd, median=med, technical_sd=tech, excess_sd=ex, P=P, slope=b[0], n_controls=int(c.sum()),
                words_outside_controls=(lw < x.min()) | (lw > x.max()))


def _between(Z, code, k):
    """sum over families of (family sum)^2 / size, for centred rows Z"""
    H = np.zeros((len(code), k))
    H[np.arange(len(code)), code] = 1
    return ((Z @ H) ** 2 / H.sum(0)).sum(1)


def orderings(label, block=None):
    """number of different ways to give the labels to the samples (inside the blocks): no permutation P can be smaller than 1 / this"""
    from math import factorial, prod
    label, block = [str(x) for x in label], [0] * len(label) if block is None else list(block)
    parts = [[x for x, b in zip(label, block) if b == c] for c in dict.fromkeys(block)]
    return prod(factorial(len(p)) // prod(factorial(p.count(x)) for x in set(p)) for p in parts)


def families(D, fam, block, rng, permutations=2000):
    """omega squared of the families and permutation P. A missing cell takes the mean of its target (adds no signal)."""
    m = np.nanmean(D, axis=1, keepdims=True)
    Z = np.where(np.isfinite(D), D, m) - m
    code = np.unique(np.asarray(fam, str), return_inverse=True)[1]
    k, n = code.max() + 1, D.shape[1]
    tot = (Z ** 2).sum(1)
    if k < 2 or k >= n:
        return np.full(len(D), np.nan), np.full(len(D), np.nan)
    ssb = _between(Z, code, k)
    msw = (tot - ssb) / (n - k)
    with np.errstate(divide="ignore", invalid="ignore"):
        w2 = (ssb - (k - 1) * msw) / (tot + msw)
    groups = [np.arange(n)] if block is None else [np.flatnonzero(np.asarray(block, str) == b) for b in dict.fromkeys(map(str, block))]
    ge = np.zeros(len(D))
    for _ in range(permutations):
        p = code.copy()
        for g in groups:
            p[g] = code[rng.permutation(g)]
        ge += _between(Z, p, k) >= ssb - 1e-9
    P = (1 + ge) / (permutations + 1)
    return np.where(tot > 0, w2, np.nan), np.where(tot > 0, P, np.nan)


LEVELS_BIC = 6.0


def separate_levels(x):
    """(number of levels, BIC of the best continuous distribution - BIC of the levels); levels = 0 when no ladder beats it by LEVELS_BIC"""
    from scipy.special import digamma, gammaln
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 8 or np.ptp(x) < 1e-6:
        return 0, np.nan
    ln = np.log(n)
    s0 = max(x.std(), 0.02)
    y = np.maximum(x, 0.01)                                        # gamma: a dosage of 0 has no logarithm
    a = 1.0
    g = np.log(y.mean()) - np.log(y).mean()
    if g > 1e-9:
        a = (3 - g + np.sqrt((g - 3) ** 2 + 24 * g)) / (12 * g)
        for _ in range(5):
            h = 1e-5 * a
            f = np.log(a) - digamma(a) - g
            a = max(1e-3, a - f / ((np.log(a + h) - digamma(a + h) - np.log(a) + digamma(a)) / h))
    b = a / y.mean()
    flat = min(n * np.log(2 * np.pi * s0 ** 2) + ((x - x.mean()) ** 2).sum() / s0 ** 2, 2 * n * np.log(np.ptp(x)),
               -2 * float((a * np.log(b) - gammaln(a) + (a - 1) * np.log(y) - b * y).sum())) + 2 * ln
    best = (np.inf, 0)
    top = np.quantile(x, 0.97)
    for K in range(1, 5):
        k = np.arange(K + 1)
        for start in {round(top, 3), round(float(np.median(x[x >= x.mean()])), 3)}:
            lo, d, s, w = float(min(x.min(), 0.1)), max(start, 0.3) / K, 0.12, np.full(K + 1, 1 / (K + 1))
            last = 0.0
            for _ in range(80):
                mu = lo + k * d
                L = w * np.exp(-0.5 * ((x[:, None] - mu) / s) ** 2) / s + 1e-300
                t = L.sum(1, keepdims=True)
                r, now = L / t, float(np.log(t).sum())
                if abs(now - last) < 1e-4:
                    break
                last = now
                m = r.sum(0)
                w = np.maximum(m / n, 1e-6)
                A, B, C_ = (r * k).sum(), (r * k * k).sum(), (r * k * x[:, None]).sum()
                det = n * B - A * A
                if det < 1e-9:
                    break
                lo, d = (B * x.sum() - A * C_) / det, (n * C_ - A * x.sum()) / det
                s = max(0.02, float(np.sqrt((r * (x[:, None] - lo - k * d) ** 2).sum() / n)))
            if lo >= 0.25 or d < 3 * s:                             # the lowest level is not low, or neighbouring levels run into each other
                continue
            L = (w * np.exp(-0.5 * ((x[:, None] - lo - k * d) / s) ** 2)).sum(1) / (s * np.sqrt(2 * np.pi)) + 1e-300
            v = -2 * np.log(L).sum() + (3 + K) * ln
            if v < best[0]:
                best = (v, K + 1)
    gain = flat - best[0]
    return (best[1] if gain >= LEVELS_BIC else 0), (gain if np.isfinite(gain) else -np.inf)


def dosage_classes(D):
    """samples per dosage class: near 0 (< 0.25), about half (0.25-0.75), about one (0.75-1.25), above (>= 1.25)"""
    e = [-np.inf, 0.25, 0.75, 1.25, np.inf]
    with np.errstate(invalid="ignore"):
        return np.stack([((D >= a) & (D < b)).sum(1) for a, b in zip(e, e[1:])], 1)
