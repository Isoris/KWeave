"""Empirical joint calibration, candidate ranking and the legacy-versus-multi-k benchmark.

Design rules taken from spec 08 v1.1:
  - reference pairs are positive (POS), negative (NEG) or difficult homologous non-counterparts (HARD: wrong
    paralogue, shared domain in a different architecture); their truth must come from evidence that is
    independent of this k-mer method;
  - all sequences of one family stay in ONE split (calibration / tuning / test); a pair whose two families
    fall in different splits is set aside (CROSS_SPLIT), never used;
  - the whole pair profile (the vector across k) is kept and scored jointly, with its covariance across k.
    Per-k P values are never multiplied and the seven k are never treated as seven independent tests;
  - strata are coarse; a sparse stratum backs off to a coarser one and the back-off level is reported;
    when even the pooled reference is too small the pair is UNCALIBRATED, no cut-off is invented;
  - the benchmark compares the legacy 4-mer score with the multi-k scores on held-out families; when the
    multi-k score does not improve, the decision is KEEP_LEGACY_4MER_PRIMARY.

A score, a percentile or a rank from this module does NOT establish orthology.
"""
import hashlib
import numpy as np
import pandas as pd

from .settings import SETTINGS
from .rng import SplitMix64

CLASSES = ("POS", "NEG", "HARD")
FEATURE_SETS = {
    "multik": ("jaccard_multiset",),
    "multik_containment": ("jaccard_multiset", "containment_min", "containment_max"),
}
METHODS = ("legacy_j4_set", "legacy_j4_weighted", "multik_mean_jaccard", "multik_joint", "multik_containment_joint")
LEGACY_METHOD = "legacy_j4_set"


# ------------------------------------------------------------------------------------------- family splits
def assign_family_splits(families, settings=None):
    """family -> split, deterministic. Families are ordered by sha256(seed | family) and cut by the split
    fractions, so the assignment of a family does not depend on the order of the input."""
    s = settings or SETTINGS
    fams = sorted(set(str(f) for f in families))
    order = sorted(fams, key=lambda f: hashlib.sha256(("%s|%s" % (s["seed"], f)).encode("utf-8")).hexdigest())
    n = len(order)
    names, fr = s["split_names"], s["split_fractions"]
    cuts, acc = [], 0.0
    for x in fr[:-1]:
        acc += x
        cuts.append(int(round(acc * n)))
    out = {}
    for i, f in enumerate(order):
        j = sum(i >= c for c in cuts)
        out[f] = names[j]
    return out


def split_of_pair(fam_a, fam_b, splits):
    a, b = splits.get(str(fam_a)), splits.get(str(fam_b))
    if a is None or b is None:
        return "NO_FAMILY"
    return a if a == b else "CROSS_SPLIT"


def check_no_leakage(ref, settings=None):
    """raise ValueError if a family occurs in more than one split among the pairs that are used"""
    s = settings or SETTINGS
    seen = {}
    used = ref[ref["split"].isin(s["split_names"])]
    for fam_col in ("family_a", "family_b"):
        for fam, sp in zip(used[fam_col].astype(str), used["split"]):
            if seen.setdefault(fam, sp) != sp:
                raise ValueError("family %s is in two splits (%s, %s)" % (fam, seen[fam], sp))
    return True


# ------------------------------------------------------------------------------------------------- strata
def stratum_parts(seq_type, len_a, len_b, lowcomp_a, lowcomp_b, settings=None):
    s = settings or SETTINGS
    lo, hi = min(len_a, len_b), max(len_a, len_b)
    b1, b2 = s["length_bins"]
    lenbin = "len<%d" % b1 if lo < b1 else ("len%d-%d" % (b1, b2 - 1) if lo < b2 else "len>=%d" % b2)
    ratio = lo / hi if hi else 0.0
    rbin = "ratio>=%.2f" % s["length_ratio_flag"] if ratio >= s["length_ratio_flag"] else "ratio<%.2f" % s["length_ratio_flag"]
    lc = "lowcomp" if max(lowcomp_a, lowcomp_b) >= s["lowcomp_flag_fraction"] else "not_lowcomp"
    return (str(seq_type), lenbin, rbin, lc)


def stratum_key(parts, level=4):
    """level 4 = full stratum; 3 drops low complexity; 2 drops the length ratio; 1 = sequence type; 0 = ALL"""
    return "|".join(parts[:level]) if level > 0 else "ALL"


def feature_columns(feature_set, settings=None):
    s = settings or SETTINGS
    return ["%s_k%d" % (m, k) for m in FEATURE_SETS[feature_set] for k in s["ks"]]


# ---------------------------------------------------------------------------------- joint Gaussian reference
class GaussianRef:
    """Reference vectors of one class in one stratum. Mean and covariance are estimated on the dimensions the
    candidate has (a k that is NA for the candidate is dropped, not imputed); the covariance is shrunk toward
    its diagonal and a variance floor is added, so it is always invertible."""

    def __init__(self, X, settings=None):
        self.X = np.asarray(X, float)
        self.s = settings or SETTINGS
        self._cache = {}

    def _fit(self, mask):
        key = mask.tobytes()
        if key not in self._cache:
            R = self.X[:, mask]
            R = R[np.isfinite(R).all(1)]
            if len(R) < 3 or R.shape[1] == 0:
                self._cache[key] = None
            else:
                mu = R.mean(0)
                S = np.atleast_2d(np.cov(R, rowvar=False, ddof=1))
                lam = self.s["cov_shrinkage"]
                S = (1 - lam) * S + lam * np.diag(np.diag(S)) + self.s["cov_variance_floor"] * np.eye(S.shape[0])
                inv = np.linalg.inv(S)
                logdet = float(np.linalg.slogdet(S)[1])
                D = R - mu
                d2ref = np.einsum("ij,jk,ik->i", D, inv, D)
                self._cache[key] = (mu, inv, logdet, np.sort(d2ref), len(R))
        return self._cache[key]

    def score(self, x):
        """dict(d2, logdet, share, n, n_dims); share = share of the reference pairs at least as far from the
        class centre as x (empirical, on the joint distance; 1 = at the centre, 0 = outside every reference pair)"""
        x = np.asarray(x, float)
        mask = np.isfinite(x)
        fit = self._fit(mask) if mask.any() else None
        if fit is None:
            return dict(d2=np.nan, logdet=np.nan, share=np.nan, n=0, n_dims=int(mask.sum()))
        mu, inv, logdet, d2ref, n = fit
        d = x[mask] - mu
        d2 = float(d @ inv @ d)
        share = float((d2ref >= d2 - 1e-12).mean())
        return dict(d2=d2, logdet=logdet, share=share, n=n, n_dims=int(mask.sum()))


class Reference:
    """The calibration-split reference panel: wide pair vectors with label_class and stratum parts."""

    def __init__(self, vectors, settings=None, split="calibration"):
        self.s = settings or SETTINGS
        v = vectors[vectors["split"] == split].copy()
        v["multik_mean_jaccard"] = [multik_mean(r, self.s) for r in v.to_dict("records")]
        self.v = v
        self._parts = [tuple(x.split("|")) for x in v["stratum"]]
        self._g, self._m, self._x = {}, {}, {}

    def n_available(self):
        return {c: int((self.v["label_class"] == c).sum()) for c in CLASSES}

    def _rows(self, cls, parts, level):
        key = (cls, level, stratum_key(parts, level))
        if key not in self._m:
            cl = self.v["label_class"].values
            self._m[key] = np.array([cl[i] == cls and stratum_key(p, level) == key[2]
                                     for i, p in enumerate(self._parts)], bool)
        return self._m[key]

    def pick_level(self, parts, classes):
        """most specific back-off level at which every requested class has min_stratum_n reference pairs"""
        for level in (4, 3, 2, 1, 0):
            if all(int(self._rows(c, parts, level).sum()) >= self.s["min_stratum_n"] for c in classes):
                return level
        return None

    def gaussian(self, cls, parts, level, feature_set):
        key = (cls, stratum_key(parts, level), feature_set)
        if key not in self._g:
            m = self._rows(cls, parts, level)
            self._g[key] = GaussianRef(self.v.loc[m, feature_columns(feature_set, self.s)].values, self.s)
        return self._g[key]

    def scalar(self, cls, parts, level, column):
        key = (cls, level, stratum_key(parts, level), column)
        if key not in self._x:
            x = self.v.loc[self._rows(cls, parts, level), column].values.astype(float)
            self._x[key] = x[np.isfinite(x)]
        return self._x[key]


def _contrast(ref, parts, x, cls, feature_set):
    """POS versus one contrast class at the most specific stratum level where both have enough reference pairs"""
    level = ref.pick_level(parts, ("POS", cls))
    if level is None:
        return None
    pos = ref.gaussian("POS", parts, level, feature_set).score(x)
    con = ref.gaussian(cls, parts, level, feature_set).score(x)
    ok = np.isfinite(pos["d2"]) and np.isfinite(con["d2"])
    llr = 0.5 * (con["d2"] + con["logdet"] - pos["d2"] - pos["logdet"]) if ok else np.nan
    return dict(level=level, llr=llr, pos=pos, con=con)


def joint_score(row, ref, feature_set):
    """Joint score of one pair (a row of the wide pair table) against the reference.
    llr_vs_neg / llr_vs_hard = Gaussian log-likelihood ratio POS versus that class on the whole profile vector
    (positive = closer to the POS reference than to that class). share_* = empirical share of that class'
    reference pairs at least as far from its centre as the pair (joint distance; no product of per-k P values).
    stratum_used / backoff_level describe the POS-versus-NEG reference, rank_stratum_used the POS-versus-HARD one.
    The ratio is NOT monotone in similarity: a pair unlike both classes can score low. nan + UNCALIBRATED when
    the reference is too small."""
    parts = tuple(str(row["stratum"]).split("|"))
    x = np.array([row[c] for c in feature_columns(feature_set, ref.s)], float)
    out = dict(llr_vs_neg=np.nan, llr_vs_hard=np.nan, share_pos=np.nan, share_neg=np.nan, share_hard=np.nan,
               stratum_used="none", backoff_level=-1, rank_stratum_used="none", n_pos=0, n_neg=0, n_hard=0,
               n_dims=int(np.isfinite(x).sum()), calibration="UNCALIBRATED")
    c = _contrast(ref, parts, x, "NEG", feature_set)
    if c is not None:
        out.update(llr_vs_neg=c["llr"], share_pos=c["pos"]["share"], share_neg=c["con"]["share"], n_pos=c["pos"]["n"],
                   n_neg=c["con"]["n"], stratum_used=stratum_key(parts, c["level"]), backoff_level=4 - c["level"])
        if np.isfinite(c["llr"]):
            out["calibration"] = "calibrated" if c["level"] == 4 else "calibrated_backoff"
    h = _contrast(ref, parts, x, "HARD", feature_set)
    if h is not None:
        out.update(llr_vs_hard=h["llr"], share_hard=h["con"]["share"], n_hard=h["con"]["n"],
                   rank_stratum_used=stratum_key(parts, h["level"]))
    return out


def scalar_shares(value, row, ref, column):
    """for a one-number score: share of POS reference pairs at or below the value, share of NEG / HARD
    reference pairs at or above it (small share = the value is unlike that class)"""
    parts = tuple(str(row["stratum"]).split("|"))
    out = dict(share_pos=np.nan, share_neg=np.nan, share_hard=np.nan, stratum_used="none", backoff_level=-1,
               rank_stratum_used="none", n_pos=0, n_neg=0, n_hard=0, calibration="UNCALIBRATED")
    if not np.isfinite(value):
        return out
    level = ref.pick_level(parts, ("POS", "NEG"))
    if level is not None:
        p, n = ref.scalar("POS", parts, level, column), ref.scalar("NEG", parts, level, column)
        out.update(stratum_used=stratum_key(parts, level), backoff_level=4 - level, n_pos=len(p), n_neg=len(n),
                   share_pos=float((p <= value).mean()) if len(p) else np.nan,
                   share_neg=float((n >= value).mean()) if len(n) else np.nan,
                   calibration="calibrated" if level == 4 else "calibrated_backoff")
    level = ref.pick_level(parts, ("POS", "HARD"))
    if level is not None:
        h = ref.scalar("HARD", parts, level, column)
        out.update(n_hard=len(h), share_hard=float((h >= value).mean()) if len(h) else np.nan,
                   rank_stratum_used=stratum_key(parts, level))
    return out


def reference_profiles(vectors, settings=None, split="calibration"):
    """quantile table of the calibration split: stratum (every back-off level) x class x measure x k"""
    s = settings or SETTINGS
    v = vectors[vectors["split"] == split]
    rows = []
    measures = ("jaccard_set", "jaccard_multiset", "containment_a_in_b", "containment_b_in_a",
                "containment_min", "containment_max")
    parts = [tuple(x.split("|")) for x in v["stratum"]]
    for level in (4, 3, 2, 1, 0):
        keys = sorted(set(stratum_key(p, level) for p in parts))
        for key in keys:
            m = np.array([stratum_key(p, level) == key for p in parts], bool)
            for cls in CLASSES:
                sub = v[m & (v["label_class"].values == cls)]
                if not len(sub):
                    continue
                for meas in measures:
                    for k in s["ks"]:
                        x = sub["%s_k%d" % (meas, k)].values.astype(float)
                        x = x[np.isfinite(x)]
                        q = np.percentile(x, [5, 25, 50, 75, 95]) if len(x) else [np.nan] * 5
                        rows.append(dict(stratum=key, backoff_level=4 - level, label_class=cls, measure=meas, k=k,
                                         n_pairs=len(sub), n_assessed=len(x), p05=q[0], p25=q[1], median=q[2],
                                         p75=q[3], p95=q[4],
                                         usable=bool(len(sub) >= s["min_stratum_n"]), reference_version=s.get("_version", "")))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------- candidate ranking
def multik_mean(row, settings=None):
    """plain multi-k summary: mean of the multiset Jaccard over the k that are assessable (no reference needed)"""
    s = settings or SETTINGS
    x = np.array([row["jaccard_multiset_k%d" % k] for k in s["ks"]], float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else np.nan


def method_scores(wide, ref, settings=None):
    """Per pair (row of the wide table): the score of every method + reference shares. Long table.
      legacy_j4_set             the legacy distinct-set 4-mer Jaccard (baseline, unchanged)
      legacy_j4_weighted        the legacy weighted (multiset) 4-mer Jaccard of the domain comparison
      multik_mean_jaccard       mean multiset Jaccard over k = 2..8 ("multi-k alone", no reference)
      multik_joint              joint Gaussian log-likelihood ratio on the multiset Jaccard profile
      multik_containment_joint  the same on Jaccard + both directional containments ("multi-k + containment")
    score = value used for ranking; score_class = value used for POS-versus-NEG classification."""
    s = settings or SETTINGS
    keep = ("pair_id", "query_id", "candidate_id", "seq_a", "seq_b", "split", "is_true", "family", "label", "label_class",
            "stratum", "flags")
    rows = []
    for r in wide.to_dict("records"):
        base = {c: r[c] for c in keep if c in r}
        mean = multik_mean(r, s)
        for meth, val, col in ((LEGACY_METHOD, float(r["legacy_j4_distinct_set"]), "legacy_j4_distinct_set"),
                               ("legacy_j4_weighted", float(r["legacy_j4_weighted_c06"]), "legacy_j4_weighted_c06"),
                               ("multik_mean_jaccard", mean, "multik_mean_jaccard")):
            d = dict(base, method=meth, score=val, score_class=val, contrast_used="none", n_dims=1)
            d.update(scalar_shares(val, r, ref, col))
            rows.append(d)
        for meth, fs in (("multik_joint", "multik"), ("multik_containment_joint", "multik_containment")):
            j = joint_score(r, ref, fs)
            contrast = s["rank_contrast"]
            score = j["llr_vs_hard"] if contrast == "HARD" else j["llr_vs_neg"]
            if not np.isfinite(score):
                contrast, score = "NEG", j["llr_vs_neg"]
            if not np.isfinite(score):
                contrast = "none"
            d = dict(base, method=meth, score=score, score_class=j["llr_vs_neg"], contrast_used=contrast)
            d.update({k: j[k] for k in ("share_pos", "share_neg", "share_hard", "stratum_used", "backoff_level",
                                        "rank_stratum_used", "n_pos", "n_neg", "n_hard", "n_dims", "calibration")})
            rows.append(d)
    return pd.DataFrame(rows)


def rank_candidates(scores, settings=None):
    """Rank the candidates of every query within every method. Adds rank (1 = best), margin_to_next
    (score minus the next candidate's score) and ambiguity:
      NOT_SCORED         no score (NA profile or UNCALIBRATED)
      SINGLE_CANDIDATE   only one scored candidate, no margin
      AMBIGUOUS_TIE      top-1 and top-2 have the same score
      AMBIGUOUS_MARGIN   top-1 minus top-2 below the margin of the settings (proposal)
      separated          otherwise
    The ambiguity value describes the query (same on all its rows). Ties are ordered by candidate id."""
    s = settings or SETTINGS
    out = []
    for (meth, q), g in scores.groupby(["method", "query_id"], sort=True):
        g = g.copy()
        g["_ok"] = np.isfinite(g["score"].astype(float))
        g = g.sort_values(["_ok", "score", "candidate_id"], ascending=[False, False, True], kind="mergesort")
        sc = g["score"].astype(float).values
        ok = g["_ok"].values
        nok = int(ok.sum())
        margin = np.full(len(g), np.nan)
        for i in range(nok - 1):
            margin[i] = sc[i] - sc[i + 1]
        thr = s["ambiguity_margin_llr"] if meth.endswith("_joint") else s["ambiguity_margin_jaccard"]
        if nok == 0:
            amb = "NOT_SCORED"
        elif nok == 1:
            amb = "SINGLE_CANDIDATE"
        elif margin[0] == 0:
            amb = "AMBIGUOUS_TIE"
        elif margin[0] < thr:
            amb = "AMBIGUOUS_MARGIN"
        else:
            amb = "separated"
        g["rank"] = np.where(ok, np.arange(1, len(g) + 1), 0)
        g["margin_to_next"] = margin
        g["ambiguity"] = amb
        g["n_candidates"] = len(g)
        out.append(g.drop(columns="_ok"))
    return pd.concat(out, ignore_index=True) if out else scores.assign(rank=[], margin_to_next=[], ambiguity=[])


# ------------------------------------------------------------------------------------------------ benchmark
def _threshold_youden(scores, is_pos):
    """threshold (score >= thr = positive) with the largest TPR - FPR on the tuning pairs; ties -> larger thr"""
    ok = np.isfinite(scores)
    sc, y = scores[ok], is_pos[ok]
    if not len(sc) or y.sum() == 0 or (~y).sum() == 0:
        return np.nan
    best, thr = -np.inf, np.nan
    for t in np.unique(sc):
        j = (sc[y] >= t).mean() - (sc[~y] >= t).mean()
        if j > best or (j == best and t > thr):
            best, thr = j, t
    return float(thr)


def _top_stats(rk):
    """per query: top-1 correct, true within top 2, ambiguity, margin, family"""
    rows = []
    for q, g in rk.groupby("query_id", sort=True):
        t = g[g["is_true"].astype(int) == 1]
        if len(t) != 1:
            continue
        r = int(t["rank"].iloc[0])
        top = g[g["rank"] == 1]
        rows.append(dict(query_id=q, family=str(g["family"].iloc[0]), top1=int(r == 1), top2=int(r in (1, 2)),
                         ambiguous=int(str(g["ambiguity"].iloc[0]).startswith("AMBIGUOUS")),
                         margin=float(top["margin_to_next"].iloc[0]) if len(top) else np.nan))
    return pd.DataFrame(rows)


def _family_bootstrap(frames, col, settings, name):
    """Family-level resampling: whole families are drawn with replacement (all queries of a family together).
    frames = [(sign, per-query table)]; the statistic is sum over frames of sign x mean(col), so a paired
    difference between two methods uses the same drawn families for both."""
    s = settings
    fams = sorted(set().union(*[set(d["family"]) for _, d in frames]))
    if not fams:
        return np.nan, np.nan
    rng = SplitMix64(s["seed"], "bootstrap", name)
    tabs = []
    for sign, d in frames:
        g = d.groupby("family")[col].agg(["sum", "count"]).reindex(fams).fillna(0.0)
        tabs.append((sign, g["sum"].values.astype(float), g["count"].values.astype(float)))
    vals = []
    for _ in range(s["bootstrap_n"]):
        idx = np.array([rng.below(len(fams)) for _ in fams])
        v = 0.0
        for sign, sm, ct in tabs:
            n = ct[idx].sum()
            v += sign * (sm[idx].sum() / n if n else np.nan)
        vals.append(v)
    lo, hi = np.nanpercentile(vals, s["bootstrap_ci"])
    return float(lo), float(hi)


def benchmark(rankings, ref_scores, settings=None):
    """Legacy 4-mer versus multi-k on the held-out TEST families.
    rankings   = output of rank_candidates on candidate sets with an is_true column and a split column
    ref_scores = output of method_scores on the reference pairs (label_class, split)
    Returns (table, decision). Tasks: ranking (top-1, top-2, ambiguity, margin; family bootstrap) and
    classification POS versus NEG (threshold chosen on the TUNING split, applied to TEST; HARD pairs reported
    as their own false-positive share). decision = KEEP_LEGACY_4MER_PRIMARY unless a multi-k method has a
    top-1 gain over the legacy score whose family-bootstrap interval excludes 0."""
    s = settings or SETTINGS
    rows = []
    test_rk = rankings[rankings["split"] == "test"]
    per = {m: _top_stats(test_rk[test_rk["method"] == m]) for m in METHODS}
    gains = {}
    for m in METHODS:
        d = per[m]
        n = len(d)
        if n == 0:
            rows.append(dict(method=m, task="ranking", metric="top1_accuracy", value=np.nan, ci_low=np.nan, ci_high=np.nan,
                             n=0, split="test", note="no test query with exactly one true candidate"))
            continue
        for metric, col in (("top1_accuracy", "top1"), ("top2_accuracy", "top2"), ("ambiguous_share", "ambiguous")):
            lo, hi = _family_bootstrap([(1, d)], col, s, "%s|%s" % (m, metric))
            rows.append(dict(method=m, task="ranking", metric=metric, value=float(d[col].mean()), ci_low=lo, ci_high=hi,
                             n=n, split="test", note="family bootstrap, %d families" % d["family"].nunique()))
        rows.append(dict(method=m, task="ranking", metric="median_margin_top1", value=float(np.nanmedian(d["margin"])),
                         ci_low=np.nan, ci_high=np.nan, n=n, split="test",
                         note="score units differ between methods; not comparable across methods"))
        if m != LEGACY_METHOD and len(per[LEGACY_METHOD]):
            gain = float(d["top1"].mean() - per[LEGACY_METHOD]["top1"].mean())
            lo, hi = _family_bootstrap([(1, d), (-1, per[LEGACY_METHOD])], "top1", s, "%s|gain" % m)
            gains[m] = (gain, lo, hi)
            rows.append(dict(method=m, task="ranking", metric="top1_gain_vs_legacy_j4_set", value=gain, ci_low=lo, ci_high=hi,
                             n=n, split="test", note="paired on queries; family bootstrap"))
    for m in METHODS:
        d = ref_scores[ref_scores["method"] == m]
        tun, tst = d[d["split"] == "tuning"], d[d["split"] == "test"]
        tun2 = tun[tun["label_class"].isin(("POS", "NEG"))]
        thr = _threshold_youden(tun2["score_class"].values.astype(float), (tun2["label_class"] == "POS").values) \
            if len(tun2) else np.nan
        sc = tst["score_class"].values.astype(float)
        pred = np.isfinite(sc) & (sc >= thr) if np.isfinite(thr) else np.zeros(len(tst), bool)
        cls = tst["label_class"].values
        tp, fp = int((pred & (cls == "POS")).sum()), int((pred & (cls == "NEG")).sum())
        npos, nneg, nhard = int((cls == "POS").sum()), int((cls == "NEG").sum()), int((cls == "HARD").sum())
        note = "threshold from the tuning split (largest TPR - FPR)"
        for metric, val, n in (("threshold", thr, len(tun2)),
                               ("recall_pos", tp / npos if npos else np.nan, npos),
                               ("false_positive_rate_neg", fp / nneg if nneg else np.nan, nneg),
                               ("precision_pos_vs_neg", tp / (tp + fp) if (tp + fp) else np.nan, tp + fp),
                               ("share_hard_called_positive", float((pred & (cls == "HARD")).sum()) / nhard if nhard else np.nan, nhard),
                               ("not_scored", float((~np.isfinite(sc)).sum()), len(tst))):
            rows.append(dict(method=m, task="classification", metric=metric, value=val, ci_low=np.nan, ci_high=np.nan,
                             n=n, split="tuning" if metric == "threshold" else "test", note=note))
    better = [m for m, (g, lo, hi) in gains.items() if np.isfinite(lo) and lo > 0]
    decision = "MULTIK_IMPROVES_TOP1_ON_THIS_BENCHMARK:" + ",".join(better) if better else "KEEP_LEGACY_4MER_PRIMARY"
    rows.append(dict(method="DECISION", task="stop_rule", metric=decision, value=np.nan, ci_low=np.nan, ci_high=np.nan,
                     n=len(per[LEGACY_METHOD]), split="test",
                     note="rule: a multi-k method replaces nothing unless its top-1 gain interval excludes 0; "
                          "valid only for the benchmark it was run on"))
    return pd.DataFrame(rows), decision


def changed_matches(rankings):
    """queries whose top-1 candidate differs between the legacy J4 set score and another method"""
    top = rankings[rankings["rank"] == 1]
    leg = top[top["method"] == LEGACY_METHOD].set_index("query_id")
    rows = []
    for m in METHODS:
        if m == LEGACY_METHOD:
            continue
        cur = top[top["method"] == m].set_index("query_id")
        for q in sorted(set(leg.index) & set(cur.index)):
            a, b = leg.loc[q], cur.loc[q]
            if a["candidate_id"] != b["candidate_id"]:
                rows.append(dict(query_id=q, split=a.get("split", ""), method=m,
                                 legacy_top1=a["candidate_id"], legacy_score=a["score"], legacy_ambiguity=a["ambiguity"],
                                 legacy_top1_is_true=a.get("is_true", ""),
                                 method_top1=b["candidate_id"], method_score=b["score"], method_ambiguity=b["ambiguity"],
                                 method_top1_is_true=b.get("is_true", ""),
                                 action="inspect with alignment and Pfam / synteny evidence before any change"))
    cols = ["query_id", "split", "method", "legacy_top1", "legacy_score", "legacy_ambiguity", "legacy_top1_is_true",
            "method_top1", "method_score", "method_ambiguity", "method_top1_is_true", "action"]
    return pd.DataFrame(rows, columns=cols)
