"""Tables built from core.measure: the per-pair table, the controls, the calibration and the class counts.
Generic (two Genome objects + a list of one-to-one pairs); the project-specific loading is in real.py."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aamultik.rng import SplitMix64                     # noqa: E402  (portable seeded generator of this lane)
from . import core                                      # noqa: E402

MEASURE_COLS = ["n_left_a", "n_right_a", "n_left_b", "n_right_b", "n_partner_a", "n_partner_b", "shared", "shared_left",
                "shared_right", "shared_frac_a", "shared_frac_b", "shared_frac", "order_chain_forward", "order_chain_reversed",
                "order_chain", "order_frac", "block_direction", "side_frac", "focal_rel", "nb_rel_same", "nb_rel_opposite",
                "orient_agree_focal", "orient_agree_direction", "chr_end", "tandem_a", "tandem_b", "gap_in_window",
                "excluded_window"]
POS_COLS = ["pos_offset", "pos_other_at_predicted", "adjacent_tandem", "pos_inside_interval", "pos_one_sided", "imm_agree", "imm_n"]


def corresponding_chromosomes(A, B, pairs, settings=None):
    """{chromosome of A: set of chromosomes of B that hold at least corresponding_min_share of its pairs}"""
    s = settings or core.SETTINGS
    cnt = {}
    for a, b in pairs:
        ca, cb = A.chrom[A.index[a]], B.chrom[B.index[b]]
        cnt.setdefault(ca, {}).setdefault(cb, 0)
        cnt[ca][cb] += 1
    return {ca: {cb for cb, n in d.items() if n / sum(d.values()) >= s["corresponding_min_share"]} for ca, d in cnt.items()}


def pair_table_reference(A, B, pairs, settings=None, gaps_a=None, gaps_b=None, excl_a=None, excl_b=None, pair_ids=None):
    """REFERENCE (per-pair loop; kept for the tests, which require the fast version to give the same table).
    Long table: one row per pair and window. gaps_* / excl_* = {chromosome: sorted [(start0, end0)]}.
    Flags: chr_end (window cut by a chromosome end, either genome), gap_in_window (an assembly gap lies inside the
    window span, either genome), excluded_focal (a focal gene lies in an excluded assembly interval),
    excluded_window (the window span touches one), noncorresponding_chrom, tandem_a / tandem_b (window genes
    whose orthogroup occurs more than once in the window)."""
    s = settings or core.SETTINGS
    pa, pb = core.partner_arrays(A, B, pairs)
    cpa, cpb = core.cum_partnered(pa), core.cum_partnered(pb)
    corr = corresponding_chromosomes(A, B, pairs, s)
    gaps_a, gaps_b, excl_a, excl_b = (x or {} for x in (gaps_a, gaps_b, excl_a, excl_b))
    rows = []
    for n, (a, b) in enumerate(pairs):
        ai, bi = A.index[a], B.index[b]
        ca, cb = A.chrom[ai], B.chrom[bi]
        foc_ex = int(core.overlaps((A.start[ai], A.end[ai]), excl_a.get(ca, ())) or
                     core.overlaps((B.start[bi], B.end[bi]), excl_b.get(cb, ())))
        for W in s["windows"]:
            m = core.measure(A, B, ai, bi, W, pa, pb, s, cpa, cpb)
            m["gap_in_window"] = int(core.overlaps(m["span_a"], gaps_a.get(ca, ())) or core.overlaps(m["span_b"], gaps_b.get(cb, ())))
            m["excluded_window"] = int(core.overlaps(m["span_a"], excl_a.get(ca, ())) or core.overlaps(m["span_b"], excl_b.get(cb, ())))
            r = dict(pair_id=pair_ids[n] if pair_ids else "%s__%s" % (a, b), a_id=a, b_id=b, chrom_a=ca, rank_a=A.rank(ai),
                     start_a=A.start[ai], end_a=A.end[ai], strand_a="+" if A.strand[ai] == 1 else "-",
                     chrom_b=cb, rank_b=B.rank(bi), start_b=B.start[bi], end_b=B.end[bi], strand_b="+" if B.strand[bi] == 1 else "-",
                     noncorresponding_chrom=int(cb not in corr.get(ca, ())), excluded_focal=foc_ex, W=W)
            r.update({k: m[k] for k in MEASURE_COLS + POS_COLS})
            rows.append(r)
    return pd.DataFrame(rows)


KEEP = ("shared", "shared_frac", "n_partner_a", "n_partner_b", "order_frac", "side_frac", "orient_agree_direction", "block_direction",
        "pos_offset", "pos_other_at_predicted", "adjacent_tandem", "pos_inside_interval", "pos_one_sided", "imm_agree", "imm_n")


def control_replacements(B, bis, settings=None):
    """the replacement partners of every pair, drawn in a fixed order: {group: [index in B or None]}"""
    s = settings or core.SETTINGS
    rng = SplitMix64(s["seed"], "oto-controls")
    out = {"NEG-shifted-k%d" % k: [] for k in s["shift_ranks"]}
    out["NEG-mismatched-same-chromosome"], out["NEG-mismatched-other-chromosome"] = [], []
    for bi in bis:
        for k in s["shift_ranks"]:
            out["NEG-shifted-k%d" % k].append(control_or_none(B, bi, "shift", rng, k))
        out["NEG-mismatched-same-chromosome"].append(control_or_none(B, bi, "same_chrom", rng))
        out["NEG-mismatched-other-chromosome"].append(control_or_none(B, bi, "other_chrom", rng))
    return out


def controls_reference(A, B, pairs, settings=None, pos_pairs=None, keep=KEEP):
    """REFERENCE (per-pair loop). Long table of control observations: group, W, pair index + the kept measures.
    Groups (labels as they appear in every table and figure):
      observed                         the true pairs
      POS-long-block-anchor            true pairs named in pos_pairs (set of (a, b)); skipped when None
      NEG-shifted-k<k>                 partner replaced by the gene k ranks away on the same chromosome
      NEG-mismatched-same-chromosome   partner replaced by a random gene of the same chromosome
      NEG-mismatched-other-chromosome  partner replaced by a random gene of another chromosome
      NEG-permuted-gene-order          gene order of genome B shuffled within every chromosome"""
    s = settings or core.SETTINGS
    pa, pb = core.partner_arrays(A, B, pairs)
    rng = SplitMix64(s["seed"], "oto-controls")
    Bp = B.permuted(SplitMix64(s["seed"], "oto-permutation"))
    ppa, ppb = core.partner_arrays(A, Bp, pairs)
    ca, cb, pca, pcb = (core.cum_partnered(x) for x in (pa, pb, ppa, ppb))
    rows = []

    def add(group, n, m):
        d = dict(group=group, pair_index=n, W=m["W"])
        d.update({k: m[k] for k in keep})
        rows.append(d)

    for n, (a, b) in enumerate(pairs):
        ai, bi = A.index[a], B.index[b]
        repl = [("NEG-shifted-k%d" % k, control_or_none(B, bi, "shift", rng, k)) for k in s["shift_ranks"]]
        repl.append(("NEG-mismatched-same-chromosome", control_or_none(B, bi, "same_chrom", rng)))
        repl.append(("NEG-mismatched-other-chromosome", control_or_none(B, bi, "other_chrom", rng)))
        for W in s["windows"]:
            m = core.measure(A, B, ai, bi, W, pa, pb, s, ca, cb)
            add("observed", n, m)
            if pos_pairs is not None and (a, b) in pos_pairs:
                add("POS-long-block-anchor", n, m)
            for g, j in repl:
                if j is not None:
                    add(g, n, core.measure(A, B, ai, j, W, pa, pb, s, ca, cb))
            add("NEG-permuted-gene-order", n, core.measure(A, Bp, ai, Bp.index[b], W, ppa, ppb, s, pca, pcb))
    return pd.DataFrame(rows)


def control_or_none(B, bi, kind, rng, k=0):
    j = core.control_partners(B, bi, kind, rng, k)
    return None if j < 0 else j


def neg_groups_for(W, groups):
    """NEG- groups pooled for the threshold of window W: mismatched partners, permuted order, and shifts beyond
    the window of both genes (k > 2W). Shifts inside the window keep most neighbours by construction and are
    reported, not pooled: neighbourhood content cannot place a gene more finely than its window."""
    out = set()
    for g in groups:
        if g.startswith("NEG-shifted-k"):
            if int(g.rsplit("k", 1)[1]) > 2 * W:
                out.add(g)
        elif g.startswith("NEG-"):
            out.add(g)
    return out


def _calibrate_fast(vals, neg, s):
    """core.calibrate with numpy (same rows, same threshold; the tests compare the two)"""
    scan, chosen = [], float("nan")
    arr = {}
    for g, v in vals.items():
        a = np.array(v, float).reshape(-1, 4)
        ass = np.minimum(a[:, 2], a[:, 3]) >= s["min_partner"]
        arr[g] = (len(a), int(ass.sum()), ass & (a[:, 0] >= s["min_shared"]), a[:, 1])
    for t in s["threshold_grid"]:
        ps = pn = 0
        for g, (n, nass, base, frac) in arr.items():
            with np.errstate(invalid="ignore"):
                sup = int((base & (frac >= t - 1e-12)).sum())
            scan.append(dict(threshold=t, group=g, n=n, n_assessable=nass, supported=sup,
                             share_all=sup / n if n else float("nan"), share_assessable=sup / nass if nass else float("nan")))
            if g in neg:
                ps += sup
                pn += nass
        fsr = ps / pn if pn else float("nan")
        scan.append(dict(threshold=t, group="NEG-pooled", n=pn, n_assessable=pn, supported=ps, share_all=fsr, share_assessable=fsr))
        if chosen != chosen and fsr == fsr and fsr <= s["target_false_support"]:
            chosen = t
    return chosen, scan


def calibrate_all(ctrl, settings=None, reference=False):
    """per window: threshold + scan table. Returns ({W: threshold}, scan DataFrame with a W column and a
    'pooled_for_threshold' flag)."""
    s = settings or core.SETTINGS
    thr, scans = {}, []
    for W in s["windows"]:
        c = ctrl[ctrl["W"] == W]
        vals = {g: list(zip(d["shared"], d["shared_frac"], d["n_partner_a"], d["n_partner_b"])) for g, d in c.groupby("group", sort=True)}
        neg = neg_groups_for(W, vals)
        t, scan = (core.calibrate if reference else _calibrate_fast)(vals, neg, s)
        thr[W] = t
        for r in scan:
            r.update(W=W, pooled_for_threshold=int(r["group"] in neg), chosen=int(r["threshold"] == t))
        scans += scan
    return thr, pd.DataFrame(scans)[["W", "threshold", "chosen", "group", "pooled_for_threshold", "n", "n_assessable", "supported",
                                      "share_all", "share_assessable"]]


def add_classes(tab, thr, settings=None):
    """adds 'class' (supported / discordant / unresolved) and 'threshold' to a long pair table (rule of core.classify)"""
    s = settings or core.SETTINGS
    tab = tab.copy()
    tab["threshold"] = tab["W"].map(thr)
    t = tab["threshold"].values.astype(float)
    ass = np.minimum(tab["n_partner_a"].values, tab["n_partner_b"].values) >= s["min_partner"]
    with np.errstate(invalid="ignore"):
        sup = ass & (tab["shared"].values >= s["min_shared"]) & (tab["shared_frac"].values >= t - 1e-12)
    tab["class"] = np.where(np.isnan(t), "not_calibrated", np.where(~ass, "unresolved", np.where(sup, "supported", "discordant")))
    return tab


def class_counts(tab, label, mask=None):
    """rows: W x class with n, the full denominator and the assessable-only denominator"""
    rows = []
    d0 = tab if mask is None else tab[mask]
    for W, d in d0.groupby("W", sort=True):
        n = len(d)
        nass = int((d["class"] != "unresolved").sum())
        for c in ("supported", "discordant", "unresolved"):
            k = int((d["class"] == c).sum())
            rows.append(dict(pair_set=label, W=W, threshold=d["threshold"].iloc[0] if n else np.nan, **{"class": c}, n=k, n_pairs=n,
                             pct_of_pairs=100.0 * k / n if n else np.nan, n_assessable=nass,
                             pct_of_assessable=100.0 * k / nass if nass and c != "unresolved" else np.nan))
    return pd.DataFrame(rows)


def order_orientation_counts(tab, label, mask=None, settings=None):
    """among supported pairs: block direction, order, side and orientation, each on its own"""
    s = settings or core.SETTINGS
    rows = []
    d0 = tab if mask is None else tab[mask]
    for W, d in d0[d0["class"] == "supported"].groupby("W", sort=True):
        n = len(d)

        def add(measure, k, den, note):
            rows.append(dict(pair_set=label, W=W, measure=measure, n=int(k), denominator=int(den),
                             pct=100.0 * k / den if den else np.nan, note=note))
        for dirn in ("forward", "reversed", "mixed", "undetermined"):
            add("block_direction=" + dirn, (d["block_direction"] == dirn).sum(), n, "supported pairs")
        det = d[d["block_direction"].isin(["forward", "reversed"])]
        add("order_fully_collinear (order_frac = 1)", (d["order_frac"] == 1).sum(), n, "supported pairs")
        add("order_frac >= %.2f" % s["order_min"], (d["order_frac"] >= s["order_min"]).sum(), n, "supported pairs")
        add("side_frac = 1 (focal pair sits at the matching position)", (det["side_frac"] == 1).sum(), len(det), "supported, direction forward or reversed")
        add("orientation: all shared neighbours as the block direction predicts", (det["orient_agree_direction"] == 1).sum(), len(det),
            "supported, direction forward or reversed")
        add("orientation: >= 0.75 of shared neighbours as predicted", (det["orient_agree_direction"] >= 0.75).sum(), len(det),
            "supported, direction forward or reversed")
        add("focal pair orientation as the block direction predicts",
            (((det["block_direction"] == "forward") & (det["focal_rel"] == 1)) | ((det["block_direction"] == "reversed") & (det["focal_rel"] == -1))).sum(),
            len(det), "supported, direction forward or reversed")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- fast (vectorised) versions, the default
def _overlap_many(chroms, starts, ends, intervals):
    """vector form of core.overlaps for many spans: chroms = list of chromosome names, starts / ends = arrays"""
    out = np.zeros(len(starts), bool)
    chroms = np.asarray(chroms, dtype=object)
    for c, ivs in intervals.items():
        m = np.nonzero(chroms == c)[0]
        if not len(m):
            continue
        st, en = starts[m], ends[m]
        hit = np.zeros(len(m), bool)
        for a, b in ivs:
            hit |= (a < en) & (b > st - 1)
        out[m] = hit
    return out


def pair_table(A, B, pairs, settings=None, gaps_a=None, gaps_b=None, excl_a=None, excl_b=None, pair_ids=None):
    """Long table, one row per pair and window: same columns, values and row order as pair_table_reference
    (the tests require it), computed for all pairs at once (fast.measure_many)."""
    from . import fast
    s = settings or core.SETTINGS
    pa, pb = core.partner_arrays(A, B, pairs)
    corr = corresponding_chromosomes(A, B, pairs, s)
    gaps_a, gaps_b, excl_a, excl_b = (x or {} for x in (gaps_a, gaps_b, excl_a, excl_b))
    FA, FB = fast.Arrays(A), fast.Arrays(B)
    ai = np.array([A.index[a] for a, _ in pairs])
    bi = np.array([B.index[b] for _, b in pairs])
    ca_, cb_ = [A.chrom[i] for i in ai], [B.chrom[i] for i in bi]
    foc = (_overlap_many(ca_, FA.start[ai], FA.end[ai], excl_a) | _overlap_many(cb_, FB.start[bi], FB.end[bi], excl_b)).astype(int)
    base = pd.DataFrame(dict(pair_id=pair_ids if pair_ids else ["%s__%s" % p for p in pairs], a_id=[a for a, _ in pairs], b_id=[b for _, b in pairs],
                             chrom_a=ca_, rank_a=ai - FA.lo[ai], start_a=FA.start[ai], end_a=FA.end[ai], strand_a=np.where(FA.strand[ai] == 1, "+", "-"),
                             chrom_b=cb_, rank_b=bi - FB.lo[bi], start_b=FB.start[bi], end_b=FB.end[bi], strand_b=np.where(FB.strand[bi] == 1, "+", "-"),
                             noncorresponding_chrom=[int(y not in corr.get(x, ())) for x, y in zip(ca_, cb_)], excluded_focal=foc))
    parts = []
    for W in s["windows"]:
        m = fast.measure_many(FA, FB, ai, bi, W, pa, pb, s)
        m["gap_in_window"] = (_overlap_many(ca_, m["span_a0"], m["span_a1"], gaps_a) | _overlap_many(cb_, m["span_b0"], m["span_b1"], gaps_b)).astype(int)
        m["excluded_window"] = (_overlap_many(ca_, m["span_a0"], m["span_a1"], excl_a) | _overlap_many(cb_, m["span_b0"], m["span_b1"], excl_b)).astype(int)
        d = base.copy()
        d["W"] = W
        for k in MEASURE_COLS + POS_COLS:
            d[k] = m[k]
        d["_o"] = np.arange(len(d))
        parts.append(d)
    out = pd.concat(parts, ignore_index=True).sort_values(["_o", "W"], kind="mergesort").drop(columns="_o").reset_index(drop=True)
    return out


def controls(A, B, pairs, settings=None, pos_pairs=None, keep=KEEP):
    """Control observations (same groups, same random draws and same values as controls_reference; rows are
    ordered by window and group instead of by pair)."""
    from . import fast
    s = settings or core.SETTINGS
    pa, pb = core.partner_arrays(A, B, pairs)
    Bp = B.permuted(SplitMix64(s["seed"], "oto-permutation"))
    ppa, ppb = core.partner_arrays(A, Bp, pairs)
    FA, FB, FP = fast.Arrays(A), fast.Arrays(B), fast.Arrays(Bp)
    ai = np.array([A.index[a] for a, _ in pairs])
    bi = np.array([B.index[b] for _, b in pairs])
    idx = np.arange(len(pairs))
    groups = [("observed", idx, bi, FB, pa, pb)]
    if pos_pairs is not None:
        sel = np.array([p in pos_pairs for p in pairs], bool)
        groups.append(("POS-long-block-anchor", idx[sel], bi[sel], FB, pa, pb))
    for g, lst in control_replacements(B, [int(x) for x in bi], s).items():
        ok = np.array([x is not None for x in lst], bool)
        groups.append((g, idx[ok], np.array([x for x in lst if x is not None], dtype=np.int64), FB, pa, pb))
    groups.append(("NEG-permuted-gene-order", idx, np.array([Bp.index[b] for _, b in pairs]), FP, ppa, ppb))
    parts = []
    for W in s["windows"]:
        for g, ix, bj, FBx, pax, pbx in groups:
            m = fast.measure_many(FA, FBx, ai[ix], bj, W, pax, pbx, s)
            d = pd.DataFrame(dict(group=g, pair_index=ix, W=W))
            for k in keep:
                d[k] = m[k]
            parts.append(d)
    return pd.concat(parts, ignore_index=True)


def add_position_classes(tab, tolerance=0):
    """adds pos_class (needs 'class'): see core.classify_position"""
    tab = tab.copy()
    tab["pos_class"] = [core.classify_position4(c, i, t) for c, i, t in zip(tab["class"], tab["pos_inside_interval"], tab["adjacent_tandem"])]
    return tab
