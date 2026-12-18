"""Phase B0.1 rules (after the B0 verify-defeat, 7 Dec 2026).

F1  A constant 0 / 1 indicator of a decided state (and a discovery result whose units all carry the same states) is
    NO_DETECTABLE_VARIATION only when the Wilson 95 % interval of the frequency has a half-width <= the frozen frequency
    target (0.10; from 16 units); otherwise INSUFFICIENT_SAMPLING. The Wilson bound is written on the row. The split
    minimum (2 per half) is not reported for a constant indicator: it carries no information.
F2  Independence notes of the CTL union block U and of remainder_segment_k31.
F3  Contrast bootstrap ranges use the v4 partition rule: family-stratified multiplicities per original fish; the halves
    are drawn among the fish of positive multiplicity; sizes up to floor(D / 2); replicates with fewer than k sizes are
    not assessable.
F4  Wording of the superseded five-block NLR row."""
from __future__ import annotations

import math

import numpy as np

from . import sufficiency as S
from . import sufficiency2 as S2
from . import definitions as DF4
from . import sufficiency3 as S3

Z = 1.959964
STATUS = S3.STATUS_B0
CONTRAST_RANGE_NOTE = ("contrast bootstrap range (rule v4): family-stratified multiplicities per ORIGINAL informative fish; disjoint halves drawn among the fish of "
                       "positive multiplicity (a fish sits in one half only); half sizes up to floor(D / 2) of the D distinct fish of the replicate")


def wilson(k, n, z=Z):
    """Wilson score interval of k / n. Returns (lo, hi, half-width)."""
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    lo, hi = max(0.0, c - h), min(1.0, c + h)
    return lo, hi, (hi - lo) / 2.0


def constant_indicator(n_units, k_units, target_halfwidth):
    """Reading of a constant indicator (k_units = 0 or n_units). Returns dict(status, wilson_lo, wilson_hi,
    wilson_halfwidth, bound of the frequency of the state that was not observed, text)."""
    lo, hi, hw = wilson(k_units, n_units)
    bound = hi if k_units == 0 else 1.0 - lo
    ok = hw <= target_halfwidth + 1e-12
    txt = (f"constant indicator ({k_units} of {n_units} units); Wilson 95 % interval {lo:.3f}-{hi:.3f}, half-width {hw:.3f} "
           f"{'<=' if ok else '>'} target {target_halfwidth}; the state not observed has a frequency of at most {bound:.3f} (95 %)")
    return dict(status="NO_DETECTABLE_VARIATION" if ok else "INSUFFICIENT_SAMPLING", wilson_lo=round(lo, 4), wilson_hi=round(hi, 4), wilson_halfwidth=round(hw, 4),
                wilson_upper_bound_of_the_unobserved_state=round(bound, 4), text=txt)


def min_units_for_constant_indicator(target_halfwidth):
    n = 1
    while wilson(0, n)[2] > target_halfwidth + 1e-12:
        n += 1
    return n


def independence_note(block_primary, in_combined_status, shared_only, primary_channel, dependence_block="", channel=""):
    """kweave04.definitions.independence_note with the two cases of B0 verify-defeat F2."""
    if str(dependence_block) == "U":
        return "union of B1 and B2: listed, not counted (a union library; block U has no primary)"
    if str(channel) == "remainder_segment_k31":
        return "subset of the composite record words (composite_k31): listed with it, never counted separately"
    return DF4.independence_note(block_primary, in_combined_status, shared_only, primary_channel)


HISTORICAL_WORDING = {
    "five": "superseded five-block rule: disagreement among four word sets of the record AND the mapped CDS depth (same positions, other estimator); "
            "not a word-level statistic; absence of reference words is not a deletion",
    "four": "superseded four-tier rule: disagreement among four word sets of the record, two of which (OG-shared, family-shared) are aggregates of several copies; "
            "absence of reference words is not a deletion"}


def contrast_range_v4(Y, g, fam, rng, cfg, class_a1, n_boot=None):
    """Bootstrap range of the sufficient half size per object under rule v4. class_a1: A.1 class labels of the objects
    ('within tolerance of zero' / 'direction consistent' / 'direction not determined'). Returns dict of arrays:
    share (over assessable replicates), p2_5 / median / p97_5 of the minimum half size, n_assessable, text."""
    Y = np.asarray(Y, float)
    g = np.asarray(g, float)
    fam = np.asarray(fam)
    O = Y.shape[1]
    tol = cfg["effect_tolerance_abs"]
    k = cfg["k_successive_increments"]
    inf_f = [f for f in np.unique(fam) if np.ptp(g[fam == f]) > 0]
    inf = np.isin(fam, inf_f)
    ni = int(inf.sum())
    Yi, gi, fi = Y[inf], g[inf], fam[inf]
    code = {"within tolerance of zero": "zero", "direction consistent": "direction", "direction not determined": "undetermined"}
    cls = np.array([code.get(c, "undetermined") for c in class_a1])
    sizes = list(range(2, ni // 2 + 1))
    rs = cfg["range_of_sufficient_sizes"]
    nb = rs["bootstrap_replicates"] if n_boot is None else n_boot
    mins = np.full((nb, O), np.nan)
    assessable = np.zeros(nb, bool)
    for b in range(nb):
        mult = np.zeros(ni)
        for f in inf_f:
            ix = np.where(fi == f)[0]
            np.add.at(mult, ix[rng.integers(0, len(ix), len(ix))], 1.0)
        D = int((mult > 0).sum())
        m_ok = sum(1 for m in sizes if m <= D // 2)
        if m_ok < k:
            continue
        assessable[b] = True
        order = S3._orders_positive_first(rng, mult, rs["split_resamples_per_replicate"])
        rank = np.argsort(order, axis=1)
        okb = S2._ok_matrix(S2._split_contrast(Yi, gi, fi, rank, tol, mult[None, :]), cls, cfg)
        for j in range(O):
            i = S.first_sustained(list(okb[:m_ok, j]), k)
            if i is not None:
                mins[b, j] = sizes[i]
    na = int(assessable.sum())
    share, p2, md, p97, txt = [], [], [], [], []
    for j in range(O):
        if na == 0:
            share.append(float("nan")); p2.append(float("nan")); md.append(float("nan")); p97.append(float("nan"))
            txt.append("not computed: no assessable bootstrap replicate")
            continue
        r = S2.range_summary([None if not np.isfinite(v) else v for v in mins[assessable, j]], na)
        t = r["sufficient_n_range_text"]
        if na < nb:
            t += f"; {nb - na} of {nb} replicates not assessable (fewer than {k} half sizes among the distinct fish drawn)"
        share.append(r["bootstrap_share_stabilized"]); p2.append(r["minimum_n_boot_p2_5"]); md.append(r["minimum_n_boot_median"]); p97.append(r["minimum_n_boot_p97_5"])
        txt.append(t)
    return dict(share=np.array(share), p2_5=np.array(p2), median=np.array(md), p97_5=np.array(p97), n_assessable=na, n_boot=nb, text=np.array(txt),
                n_informative_fish=ni, sizes=sizes)
