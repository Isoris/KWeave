"""KW02: sensitivity and calibration from stored counts. Controls are built on REAL marker architectures; the resampling
unit is the REGION (a correlated block of overlapping words), never a single overlapping k-mer.

Why a correlation model is needed. The stored single-copy control words (BUSCO-gene words, genome-unique words) are
isolated words: one word = the reads that carry it. A real marker region is a run of overlapping words in one 150-bp
block, and its words share reads. Summing W independent control words overstates the information of a region of W
overlapping words. The number of independent word-equivalents of a region follows from geometry alone:
    a read of length L holds the word starting at p when it starts in [p - (L - k), p];
    n(s) = number of the region's words held by a read starting at s;
    m_eff = (sum_s n(s))^2 / sum_s n(s)^2 / (L - k + 1)
(m_eff = 1 for one word; 1.62 for a FULL block of 120 contiguous 31-mers and L = 134. The real architectures are
sparser: their median m_eff per region is 1.11-1.25 at k = 31 and 1.41 at k = 51 (KW02_architectures.tsv), so in practice
a CORR_BLOCK region is emulated by roughly one control word.) A pseudo-region is then emulated by
ceil(m_eff) real control words of the same fish, weighted so that the sum of squared weights is 1 / m_eff; the region
keeps the real architecture's weight (number of words x control depth).
Correlation models (reported side by side):
    CORR_BLOCK    the geometry above (primary)
    INDEP_WORDS   every word of the region = an independent control word (the assumption of the lane calibrations that
                  pool control words into word-number-matched regions)
Count operations are read-level operations because one control word count = number of reads carrying it:
    dosage d <= 1       binomial thinning of the count with p = d
    dosage d > 1        plus an independent control word thinned with p = d - 1
    coverage factor f   thinning with p = f of numerator counts; denominators x f (the control-depth noise itself is not
                        re-simulated: the denominator comes from > 3 x 10^5 words)
    absence (d = 0)     counts of NEG- words (31-mers absent from the reference) of the same fish
    divergence delta    homozygous substitutions at rate delta per base over the region; a word overlapping one is lost
                        (count from the copy = 0); adjacent words are lost together (run of k words per substitution)
    unreferenced paralogue of identity p (dosage 1): the words it shares with the target (same geometry, rate 1 - p)
                        receive its reads as well
    partial structural change g: a contiguous share g of the regions carries no copy
    k = 51              architecture of the 51-mer library, loss run of 51, m_eff with L - 50; counts thinned by the fish's
                        measured control ratio k51 / k31 (model-based; no stored per-word 51-mer control counts)
Limits (stated, not hidden): heterozygous divergence, indels, GC-dependent dropout inside divergent copies, and partial
loss of the unreferenced paralogue are not simulated; m_eff ignores read-length variation and pairing.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .estimate import unit_estimate, boot_weights, region_pattern_class

READ_LEN = 134


def m_eff(positions, k, read_len=READ_LEN):
    """Independent word-equivalents of a region whose words start at `positions` (bp offsets)."""
    p = np.unique(np.asarray(positions, np.int64))
    if p.size == 0:
        return 0.0
    span = read_len - k
    if span < 0:
        raise ValueError("read shorter than k")
    s = np.arange(p[0] - span, p[-1] + 1)
    n = np.searchsorted(p, s + span, side="right") - np.searchsorted(p, s, side="left")
    return float(n.sum()) ** 2 / float((n.astype(float) ** 2).sum()) / (span + 1)


def block_weights(me):
    """Weights of ceil(me) control words whose squared sum is 1 / me (and sum 1)."""
    n = max(1, int(np.ceil(me - 1e-9)))
    if n == 1:
        return np.array([1.0])
    a_ = n / (n - 1.0)
    b_ = -2.0 / (n - 1.0)
    c_ = 1.0 / (n - 1.0) - 1.0 / me
    disc = max(b_ * b_ - 4 * a_ * c_, 0.0)
    a = (-b_ + np.sqrt(disc)) / (2 * a_)
    b = (1.0 - a) / (n - 1.0)
    return np.r_[a, np.full(n - 1, b)]


@dataclass
class Architecture:
    """One marker architecture: per region the bp offsets of its words (within the region's block)."""
    locus: str
    name: str
    k: int
    kind: str                      # 'real' or 'generic'
    regions: list                  # list of int arrays (word start offsets)

    @property
    def n_regions(self):
        return len(self.regions)

    def words_per_region(self):
        return np.array([len(np.unique(r)) for r in self.regions], float)


def generic_architecture(locus, k, n_regions, words_per_region=120):
    return Architecture(locus, f"generic_{n_regions}x{words_per_region}", k, "generic",
                        [np.arange(words_per_region) for _ in range(n_regions)])


@dataclass
class Scenario:
    """One cell of the grid. dosage = dosage of the target copy. divergence = substitutions per base (homozygous).
    paralogue_identity = identity of an unreferenced paralogue at dosage 1 (None = none). partial = contiguous share of
    regions without the copy. coverage = thinning factor."""
    dosage: float = 1.0
    divergence: float = 0.0
    paralogue_identity: float | None = None
    partial: float = 0.0
    coverage: float = 1.0
    model: str = "CORR_BLOCK"

    def label(self):
        if self.paralogue_identity is not None:
            return "unreferenced_paralogue"
        if self.partial > 0:
            return "partial_structural_change"
        if self.divergence > 0:
            return "divergence"
        return "absence" if self.dosage == 0 else "dosage"

    def truth_present(self):
        return self.dosage > 0


class ControlPool:
    """Stored control counts of the cohort: bu_x, bu_d (fish x BUSCO-gene control words: count, expected depth from a GC
    model fitted without them), neg_x, neg_d (fish x NEG- words), ctl_depth (fish), optional k51_ratio (fish)."""

    def __init__(self, bu_x, bu_d, neg_x, neg_d, ctl_depth, k51_ratio=None, recentre=False, control_k=31):
        self.control_k = int(control_k)
        self.bu_x = np.asarray(bu_x, np.int64)
        self.bu_d = np.asarray(bu_d, float)
        self.neg_x = np.asarray(neg_x, np.int64)
        self.neg_d = np.asarray(neg_d, float)
        self.ctl_depth = np.asarray(ctl_depth, float)
        self.k51_ratio = None if k51_ratio is None else np.asarray(k51_ratio, float)
        self.n_fish = self.bu_x.shape[0]
        ok = (self.bu_d > 0).all(0)
        self.bu_x, self.bu_d = self.bu_x[:, ok], self.bu_d[:, ok]
        # per-fish offset of the positive controls: sum of BUSCO-gene word counts / sum of their GC-model depths.
        # recentre=True (phase 1.1, finding F4) divides it out, so that a 'dosage 1' pseudo-copy reads 1.0 on average.
        self.bu_offset = self.bu_x.sum(1) / self.bu_d.sum(1)
        self.recentred = bool(recentre)
        if recentre:
            self.bu_d = self.bu_d * self.bu_offset[:, None]
        okn = (self.neg_d > 0).all(0)
        self.neg_x, self.neg_d = self.neg_x[:, okn], self.neg_d[:, okn]


def _lost(positions, k, rate, n_cells, rng):
    """(n_cells, n_words) bool: word overlaps >= 1 substitution drawn at `rate` per base over the region."""
    p = np.asarray(positions, np.int64)
    p0 = p.min()
    L = int(p.max() - p0 + k)
    snp = rng.random((n_cells, L)) < rate
    cs = np.concatenate([np.zeros((n_cells, 1), np.int64), np.cumsum(snp, axis=1)], axis=1)
    return (cs[:, p - p0 + k] - cs[:, p - p0]) > 0


def _draw_ratio(pool, fish_idx, weights_slots, dosage, f, rng, neg=False):
    """Weighted ratio (count / expected depth) of control words for every cell x region.
    fish_idx (cells,); f (cells,) = thinning factor of the cell (coverage x k-mer yield); weights_slots (regions, slots).
    Control words are distinct inside one cell (random start in a shuffled pool, consecutive slots)."""
    X, D = (pool.neg_x, pool.neg_d) if neg else (pool.bu_x, pool.bu_d)
    n_pool = X.shape[1]
    R, S = weights_slots.shape
    need = R * S * (2 if (dosage > 1.0 and not neg) else 1)
    if need > n_pool:
        raise ValueError(f"architecture needs {need} distinct control words per pseudo-copy; the pool holds {n_pool}")
    perm = rng.permutation(n_pool)
    start = rng.integers(0, n_pool, fish_idx.size)
    cols = perm[(start[:, None] + np.arange(R * S)[None, :]) % n_pool]          # (cells, R*S)
    x = X[fish_idx[:, None], cols]
    d = D[fish_idx[:, None], cols]
    p = np.clip((1.0 if neg else min(dosage, 1.0)) * f, 0.0, 1.0)[:, None]
    xt = rng.binomial(x, np.broadcast_to(p, x.shape))
    ratio = xt / (d * f[:, None])
    if dosage > 1.0 and not neg:
        cols2 = perm[(start[:, None] + R * S + np.arange(R * S)[None, :]) % n_pool]
        x2 = X[fish_idx[:, None], cols2]
        d2 = D[fish_idx[:, None], cols2]
        p2 = np.clip((dosage - 1.0) * f, 0.0, 1.0)[:, None]
        ratio = ratio + rng.binomial(x2, np.broadcast_to(p2, x2.shape)) / (d2 * f[:, None])
    ratio = ratio.reshape(fish_idx.size, R, S)
    return (ratio * weights_slots[None, :, :]).sum(2)


def region_weights(arch, model, read_len=READ_LEN, indep_cap=64):
    """(regions, slots) weight matrix of the control words that emulate each region under a correlation model."""
    W = arch.words_per_region()
    if model == "CORR_BLOCK":
        ws = [block_weights(m_eff(r, arch.k, read_len)) for r in arch.regions]
    elif model == "INDEP_WORDS":
        ws = [np.full(min(int(w), indep_cap), 1.0 / min(int(w), indep_cap)) for w in W]
    else:
        raise ValueError(model)
    S = max(len(w) for w in ws)
    wslots = np.zeros((len(ws), S))
    for i, w in enumerate(ws):
        wslots[i, :len(w)] = w
    return wslots


def simulate_counts(arch: Architecture, pool: ControlPool, sc: Scenario, fish_idx, rng, read_len=READ_LEN, wslots=None):
    """Region numerators and denominators (cells x regions) of pseudo-copies of `arch` under `sc` for the given cells."""
    R = arch.n_regions
    W = arch.words_per_region()
    if wslots is None:
        wslots = region_weights(arch, sc.model, read_len)
    n_cells = fish_idx.size
    f = np.full(n_cells, float(sc.coverage))
    # port WL142 MS25: the k of the control words is a pool parameter (lane: fixed 31); an architecture at another k
    # needs the per-individual control ratio (k_arch / k_control), passed as k51_ratio / k_ratio
    if arch.k != getattr(pool, "control_k", 31):
        if pool.k51_ratio is None:
            raise ValueError(f"architecture k = {arch.k} differs from the control words' k = {getattr(pool, 'control_k', 31)}: "
                             "give the per-individual control ratio (k_arch / k_control)")
        f = f * pool.k51_ratio[fish_idx]
    ratio = _draw_ratio(pool, fish_idx, wslots, sc.dosage, f, rng, neg=(sc.dosage <= 0))
    den = W[None, :] * (pool.ctl_depth[fish_idx] * f)[:, None]
    surv = np.ones((n_cells, R))
    if sc.divergence > 0:
        for i, r in enumerate(arch.regions):
            surv[:, i] = 1.0 - _lost(np.unique(r), arch.k, sc.divergence, n_cells, rng).mean(1)
    num = den * surv * ratio
    if sc.paralogue_identity is not None:
        share = np.ones((n_cells, R))
        for i, r in enumerate(arch.regions):
            share[:, i] = 1.0 - _lost(np.unique(r), arch.k, 1.0 - sc.paralogue_identity, n_cells, rng).mean(1)
        num = num + den * share * _draw_ratio(pool, fish_idx, wslots, 1.0, f, rng)
    if sc.partial > 0 and R >= 2:
        n_del = min(R - 1, max(1, int(round(sc.partial * R))))
        st = rng.integers(0, R - n_del + 1, n_cells)
        mask = (np.arange(R)[None, :] >= st[:, None]) & (np.arange(R)[None, :] < (st + n_del)[:, None])
        num = np.where(mask, den * _draw_ratio(pool, fish_idx, wslots, 0.0, f, rng, neg=True), num)
    return num, den


def simulate(arch: Architecture, pool: ControlPool, sc: Scenario, draws, rng, boot=None, nb=1000, min_expected_obs=None,
             read_len=READ_LEN, max_elements=1_500_000, method="left-out"):
    """Simulate draws x n_fish pseudo-copies of `arch` under `sc`; estimate each with the lane rule (region resampling).
    Returns dict(est=unit_estimate result, truth, fish_idx, pattern=region pattern class). Cells are processed in chunks so
    that cells x regions x slots stays below max_elements."""
    R = arch.n_regions
    wslots = region_weights(arch, sc.model, read_len)
    fish_idx = np.repeat(np.arange(pool.n_fish), draws)
    step = max(1, int(max_elements // max(1, R * wslots.shape[1])))
    nums, dens = [], []
    for a in range(0, fish_idx.size, step):
        nu, de = simulate_counts(arch, pool, sc, fish_idx[a:a + step], rng, read_len, wslots)
        nums.append(nu)
        dens.append(de)
    num, den = np.concatenate(nums), np.concatenate(dens)
    # phase 1.1 (F3): independent resamplings per cell unless a shared matrix is passed explicitly
    est = unit_estimate(num, den, rng=rng, nb=nb, weights=boot, min_expected_obs=min_expected_obs, method=method)
    pat = region_pattern_class(est["n_low"], est["n_mid"], est["n_high"], R)
    return dict(est=est, truth=sc.dosage, fish_idx=fish_idx, pattern=pat, num=num, den=den, cluster=arch.name)


def region_bin(n):
    if n < 3:
        return "1-2"
    for lo, hi in ((3, 4), (5, 9), (10, 19), (20, 49)):
        if lo <= n <= hi:
            return f"{lo}-{hi}"
    return ">=50"


class Accumulator:
    """Sums per grid key. Metric definitions (frozen):
    detected = state presence or low; called_absent = state absent.
    sensitivity = P(detected | dosage > 0); false_absence = P(absent | dosage > 0);
    false_detection = P(detected | dosage = 0); specificity = 1 - false_detection; correct_absence = P(absent | dosage = 0);
    ambiguity = P(ambiguous); bias = mean(estimate - true copy dosage); RMSE; interval coverage = P(lo <= truth <= hi).
    Cells with n_regions < 3 are 'not resolvable' and are kept in their own bin ('1-2')."""

    def __init__(self):
        self.d = {}

    def add(self, key, res):
        est, truth = res["est"], res["truth"]
        st = est["state"]
        a = self.d.setdefault(key, dict(n=0, presence=0, low=0, absent=0, ambiguous=0, insufficient=0, not_resolvable=0,
                                        se=0.0, sse=0.0, cover=0, n_finite=0, n_interval=0, pat_n=0, uniform_absence=0, mixed_regions=0,
                                        uniform_reduced=0, truth=truth))
        cl = a.setdefault("clusters", {}).setdefault(res.get("cluster", "all"), dict(n=0, det=0, absent=0, cover=0, n_interval=0))
        cl["n"] += st.size
        cl["det"] += int(((st == "presence") | (st == "low")).sum())
        cl["absent"] += int((st == "absent").sum())
        a["n"] += st.size
        for name, col in (("presence", "presence"), ("low", "low"), ("absent", "absent"), ("ambiguous", "ambiguous"),
                          ("insufficient coverage", "insufficient"), ("not resolvable", "not_resolvable")):
            a[col] += int((st == name).sum())
        e = est["dosage"] - truth
        fin = np.isfinite(e)
        a["se"] += float(e[fin].sum())
        a["sse"] += float((e[fin] ** 2).sum())
        a["n_finite"] += int(fin.sum())
        iv = np.isfinite(est["lo"]) & np.isfinite(est["hi"])
        a["n_interval"] += int(iv.sum())
        a["cover"] += int((iv & (est["lo"] <= truth) & (truth <= est["hi"])).sum())
        cl["n_interval"] += int(iv.sum())
        cl["cover"] += int((iv & (est["lo"] <= truth) & (truth <= est["hi"])).sum())
        nonp = (st != "presence") & (st != "not resolvable") & (st != "insufficient coverage")
        a["pat_n"] += int(nonp.sum())
        for c in ("uniform_absence", "mixed_regions", "uniform_reduced"):
            a[c] += int((res["pattern"][nonp] == c).sum())

    @staticmethod
    def cluster_interval(clusters, num, den, nb=2000, seed=20261231):
        """2.5 / 97.5 % of sum(num) / sum(den) over ARCHITECTURES resampled with replacement (cluster bootstrap: the
        pseudo-copies of one architecture are not independent). One architecture: no interval (NaN, NaN)."""
        v = list(clusters.values())
        x = np.array([c[num] for c in v], float)
        d = np.array([c[den] for c in v], float)
        if len(v) < 2 or d.sum() == 0:
            return np.nan, np.nan
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(v), (nb, len(v)))
        with np.errstate(invalid="ignore", divide="ignore"):
            b = x[idx].sum(1) / d[idx].sum(1)
        lo, hi = np.nanpercentile(b, [2.5, 97.5])
        return float(lo), float(hi)

    def rows(self, key_names):
        out = []
        for key, a in self.d.items():
            n = a["n"]
            det = a["presence"] + a["low"]
            present = a["truth"] > 0
            r = dict(zip(key_names, key))
            r.update(n_pseudo_copies=n, rate_presence=a["presence"] / n, rate_low=a["low"] / n, rate_absent=a["absent"] / n,
                     rate_ambiguous=a["ambiguous"] / n, rate_insufficient_coverage=a["insufficient"] / n,
                     rate_not_resolvable=a["not_resolvable"] / n,
                     sensitivity=det / n if present else np.nan, false_absence=a["absent"] / n if present else np.nan,
                     false_detection=det / n if not present else np.nan, specificity=1 - det / n if not present else np.nan,
                     correct_absence=a["absent"] / n if not present else np.nan, ambiguity=a["ambiguous"] / n,
                     dosage_bias=a["se"] / a["n_finite"] if a["n_finite"] else np.nan,
                     rmse=float(np.sqrt(a["sse"] / a["n_finite"])) if a["n_finite"] else np.nan,
                     interval_coverage=a["cover"] / a["n_interval"] if a["n_interval"] else np.nan,
                     n_not_presence_with_pattern=a["pat_n"],
                     share_uniform_absence=a["uniform_absence"] / a["pat_n"] if a["pat_n"] else np.nan,
                     share_mixed_regions=a["mixed_regions"] / a["pat_n"] if a["pat_n"] else np.nan,
                     share_uniform_reduced=a["uniform_reduced"] / a["pat_n"] if a["pat_n"] else np.nan)
            cls = a.get("clusters", {})
            dlo, dhi = self.cluster_interval(cls, "det", "n")
            clo, chi = self.cluster_interval(cls, "cover", "n_interval")
            r.update(n_architectures=len(cls), detected_rate_cluster_lo=dlo, detected_rate_cluster_hi=dhi,
                     interval_coverage_cluster_lo=clo, interval_coverage_cluster_hi=chi)
            out.append(r)
        return out


def lane_replica(reg_num, reg_den, sizes, draws, rng, nb=1000, min_expected_obs=None, per_fish_pick=False, method="left-out"):
    """State rates of pseudo-units made of n regions drawn without replacement from a pool of precomputed control regions
    (reg_num, reg_den: fish x pool). The recipe of the lane calibrations (their region definition is the caller's)."""
    nF, nP = reg_num.shape
    rows = []
    for n in sizes:
        if n > nP:
            continue
        cnt = {}
        tot = 0
        for _ in range(draws):
            if per_fish_pick:
                pick = np.stack([rng.choice(nP, n, replace=False) for _ in range(nF)])
                nu = np.take_along_axis(reg_num, pick, 1)
                de = np.take_along_axis(reg_den, pick, 1)
            else:
                pick = rng.choice(nP, n, replace=False)
                nu, de = reg_num[:, pick], reg_den[:, pick]
            st = unit_estimate(nu, de, rng=rng, nb=nb, min_expected_obs=min_expected_obs, method=method)["state"]
            for s in st:
                cnt[s] = cnt.get(s, 0) + 1
            tot += st.size
        rows.append(dict(n_regions=n, n=tot, **{s: cnt.get(s, 0) / tot for s in ("presence", "low", "absent", "ambiguous", "insufficient coverage")}))
    return rows
