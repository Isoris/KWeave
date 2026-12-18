"""Sampling sufficiency, phase B0 rules (carry-over fixes after the A.1 recheck; author 7 Dec 2026).

Against kweave03.sufficiency2 (frozen, imported unchanged; the A.1 status of every result is still computed by it with
the same draws and is kept in status_A1):
    * Three-way reading of a stabilized result (decision WL58.A1.NEAR_CONSTANT):
        STABLE_MEASUREMENT       empirically stabilized with a direction (contrast) or an estimate (value, discovery)
        NO_DETECTABLE_VARIATION  empirically stabilized within the tolerance of zero (contrast) or without variation among
                                 decided units (state frequency, discovery); the variance is assessable and small
        NON_IDENTIFIABLE         technical: near-constant continuous input, too few informative units, single level
      INSUFFICIENT_SAMPLING and MODEL_EXTRAPOLATION are unchanged (the result is not empirically stabilized).
    * near_constant: the most frequent value (rounded to `round_decimals`) is held by >= `min_modal_share` of the units
      that enter the estimate. For a continuous target (dosage, depth) it decides NON_IDENTIFIABLE whatever the A.1 status;
      for a 0 / 1 indicator of decided states it is written but does not decide (the indicator's variance is assessable).
    * Class label: 'direction consistent' is renamed 'bootstrap direction >= 0.95 (not a test)' (recheck R2).
    * Bootstrap range of sufficient sizes for values and discovery (recheck R4): the disjoint partition is made on the
      ORIGINAL units; each replicate draws one multiplicity per original unit (multinomial N, equal probabilities) and
      applies it as a weight after the partition, so an original unit sits in one half only (as the contrast code does).
      Rule v4: the partition of a replicate is drawn among the original units of positive multiplicity (D of them), so
      every unit of a half carries weight; sizes are judged up to floor(D / 2) and 'sustained' ends there; a replicate
      with fewer than k such sizes is not assessable and is left out of the share (count reported). Rules v1-v3 kept the
      units of weight 0 inside the halves and each produced an artefact (see the frozen definitions v1-v3).
"""
from __future__ import annotations

import math

import numpy as np

from . import sufficiency as S
from . import sufficiency2 as S2

STATUS_B0 = ["STABLE_MEASUREMENT", "NO_DETECTABLE_VARIATION", "NON_IDENTIFIABLE", "MODEL_EXTRAPOLATION", "INSUFFICIENT_SAMPLING"]
CLASS_LABEL = {"direction consistent": "bootstrap direction >= 0.95 (not a test)", "within tolerance of zero": "within tolerance of zero",
               "direction not determined": "direction not determined"}
RANGE_NOTE = "bootstrap range: multiplicities per ORIGINAL unit; disjoint halves drawn among the units of positive multiplicity (a unit sits in one half only); sizes up to floor(D / 2) of the D distinct units of the replicate"


def near_constant(x, cfg):
    """(flag, modal share, modal value, n units differing from the modal value). cfg = the frozen near_constant block."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return False, float("nan"), float("nan"), 0
    v, c = np.unique(np.round(x, cfg["round_decimals"]), return_counts=True)
    j = int(np.argmax(c))
    share = c[j] / len(x)
    return bool(share >= cfg["min_modal_share"] - 1e-12), float(share), float(v[j]), int(len(x) - c[j])


def status_b0(objective, status_a1, contrast_class="", near_const=False, no_variation=False, continuous=True):
    """One B0 status per target, with the reason of a change. objective: 'contrast', 'value' or 'discovery'."""
    if status_a1 == "NON_IDENTIFIABLE":
        return "NON_IDENTIFIABLE", ""
    if near_const and continuous and objective in ("contrast", "value"):
        return "NON_IDENTIFIABLE", ("technical: near-constant input (the most frequent value is held by at least the frozen share of the units); "
                                    "agreement of samples is trivial and is not evidence of biological invariance")
    if status_a1 != "EMPIRICALLY_STABILIZED":
        return status_a1, ""
    if objective == "contrast":
        if contrast_class in ("within tolerance of zero",):
            return "NO_DETECTABLE_VARIATION", "stabilized within the tolerance of zero; within-family variance assessable"
        return "STABLE_MEASUREMENT", "stabilized with a direction"
    if no_variation:
        if objective == "value" and continuous:
            return "NON_IDENTIFIABLE", "technical: constant continuous input"
        return "NO_DETECTABLE_VARIATION", "all decided units carry the same state(s); variance assessable (decided states) and zero"
    return "STABLE_MEASUREMENT", "stabilized with an estimate"


def _weights(rng, nb, N):
    return rng.multinomial(N, np.full(N, 1.0 / N), size=nb).astype(float)


def _orders_positive_first(rng, w, R):
    """(R, N) random orders of the original units in which the units of positive multiplicity come first (random among
    themselves): the first D positions are a random permutation of the D weighted units."""
    key = rng.random((R, len(w))) + (np.asarray(w) <= 0)[None, :] * 10.0
    return np.argsort(key, axis=-1)


def _first_sustained_upto(ok, sizes, n_max, k):
    """Index of the first size from which the criterion holds up to the last size <= n_max; None when not sustained;
    'NA' when fewer than k sizes <= n_max exist (replicate not assessable)."""
    m = sum(1 for n in sizes if n <= n_max)
    if m < k:
        return "NA"
    return S.first_sustained(list(ok[:m]), k)


def _range(mins, nb):
    """mins: size, None (not stabilized) or 'NA' (not assessable). Share over the assessable replicates."""
    use = [m for m in mins if m != "NA"]
    out = S2.range_summary(use, len(use)) if use else dict(bootstrap_share_stabilized=float("nan"), sufficient_n_range_text="not computed: no assessable bootstrap replicate")
    out.update(bootstrap_replicates=nb, bootstrap_replicates_assessable=len(use), bootstrap_range_rule=RANGE_NOTE)
    if use and len(use) < nb:
        out["sufficient_n_range_text"] += f"; {nb - len(use)} of {nb} replicates not assessable (fewer than 3 sizes among the distinct units drawn)"
    return out


# ---------------------------------------------------------------------------------------------- value
def _weighted_value_ok(x, w, orders, cfg, kind):
    """x (N), w (nb, N), orders (nb, R, N) permutations of the original units. Returns (sizes, ok (nb, sizes))."""
    N = len(x)
    xs = x[orders]
    ws = np.take_along_axis(np.broadcast_to(w[:, None, :], orders.shape), orders, axis=-1)
    cw = np.cumsum(ws, -1)
    cx = np.cumsum(ws * xs, -1)
    share = cfg["share_of_resamples_min"]
    sizes = S2.informative_sizes(N)
    ok = np.zeros((w.shape[0], len(sizes)), bool)
    for i, n in enumerate(sizes):
        WA, WB, WP = cw[..., n - 1], cw[..., 2 * n - 1] - cw[..., n - 1], cw[..., n - 2]
        valid = (WA > 0) & (WB > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            mA = cx[..., n - 1] / WA
            mB = (cx[..., 2 * n - 1] - cx[..., n - 1]) / WB
            pooled = cx[..., 2 * n - 1] / cw[..., 2 * n - 1]
            prev = cx[..., n - 2] / WP
            d = np.abs(mA - mB)
            step = np.abs(mA - prev)
            if kind == "dosage":
                tol = np.where(np.abs(pooled) < cfg["low_dosage_cut"], cfg["ci_halfwidth_abs_target_low_dosage"], cfg["ci_halfwidth_rel_target"] * np.abs(pooled))
                step_ok = np.where(np.abs(prev) < cfg["low_dosage_cut"], step <= cfg["mean_change_abs_tolerance_low_dosage"], step <= cfg["mean_change_rel_tolerance"] * np.abs(prev))
            else:
                tol = cfg["frequency_ci_halfwidth_abs_target"]
                step_ok = step <= cfg["frequency_change_abs_tolerance"] + 1e-12
            split_ok = valid & (d <= tol + 1e-12)
            # B0 rule v3: the step (adding the n-th unit) is judged where the first n - 1 units AND the n-th unit carry weight.
            # v1 counted splits without weight on the first n - 1 units as failures (constant data failed); v2 still let a
            # n-th unit of weight 0 pass trivially (step = 0), which made the range lenient for rare states.
            vstep = valid & (WP > 0) & (ws[..., n - 1] > 0)
            step_ok = vstep & step_ok
        nv = valid.sum(-1)
        ns = vstep.sum(-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            s1 = np.where(nv > 0, split_ok.sum(-1) / nv, 0.0)
            s2 = np.where(ns > 0, step_ok.sum(-1) / ns, 0.0)
        ok[:, i] = (valid.mean(-1) >= cfg["split_min_share_identifiable"]) & (vstep.mean(-1) >= cfg["split_min_share_identifiable"]) & (s1 >= share) & (s2 >= share)
    return sizes, ok


def value_split3(x, rng_a1, rng_boot, cfg, kind="dosage", unit_name="fish", n_boot=None, nc_cfg=None):
    """rows and summary of kweave03.sufficiency2.value_split (same draws as A.1 when rng_a1 carries the A.1 seed key; its
    own bootstrap is switched off), plus the per-original-unit bootstrap range, near_constant and the B0 status."""
    rows, summ = S2.value_split(x, rng_a1, cfg, kind, unit_name, n_boot=0)
    x = np.asarray(x, float)
    N = len(x)
    k = cfg["k_successive_increments"]
    sizes = S2.informative_sizes(N)
    rs = cfg["range_of_sufficient_sizes"]
    nb = rs["bootstrap_replicates"] if n_boot is None else n_boot
    if summ.get("status") != "NON_IDENTIFIABLE" and len(sizes) >= k and nb:
        w = _weights(rng_boot, nb, N)
        orders = np.stack([_orders_positive_first(rng_boot, w[b], rs["split_resamples_per_replicate"]) for b in range(nb)])
        _, okb = _weighted_value_ok(x, w, orders, cfg, kind)
        mins = []
        for b in range(nb):
            j = _first_sustained_upto(okb[b], sizes, int((w[b] > 0).sum()) // 2, k)
            mins.append(j if j == "NA" else (sizes[j] if j is not None else None))
        summ.update(_range(mins, nb))
    continuous = kind != "frequency"
    nc = near_constant(x, nc_cfg) if nc_cfg is not None and np.isfinite(x).any() else (False, float("nan"), float("nan"), 0)
    summ.update(near_constant=nc[0], modal_value_share=round(nc[1], 4) if np.isfinite(nc[1]) else "", modal_value=nc[2] if np.isfinite(nc[2]) else "",
                n_units_differing_from_modal_value=nc[3], target_scale="continuous" if continuous else "0 / 1 indicator of a decided state")
    summ["status_A1"] = summ.get("status", "")
    st, why = status_b0("value", summ["status_A1"], near_const=nc[0], no_variation=bool(summ.get("no_variation_among_observed_units", False)), continuous=continuous)
    summ.update(status=st, status_B0_reason=why)
    return rows, summ


# ---------------------------------------------------------------------------------------------- discovery
def _weighted_discovery_ok(I, w, orders, cfg, rate_max):
    """I (N, S) bool, w (N) multiplicities of the original units, orders (R, N). ok per informative size."""
    N = I.shape[0]
    ok = []
    for n in S2.informative_sizes(N):
        ia, ib = orders[:, :n], orders[:, n:2 * n]
        wa, wb = w[ia], w[ib]
        valid = (wa.sum(1) > 0) & (wb.sum(1) > 0)
        if valid.mean() < cfg["split_min_share_identifiable"]:
            ok.append(False)
            continue
        A = (I[ia] & (wa > 0)[:, :, None]).any(1)
        Bw = I[ib] * wb[:, :, None]
        bs = Bw.sum((1, 2))
        known = (Bw * A[:, None, :]).sum((1, 2))
        new = (Bw * (~A)[:, None, :]).sum((1, 2))
        WB = wb.sum(1)
        cnt = Bw.sum(1)
        thr = np.maximum(2, np.ceil(cfg["common_min_share"] * WB - 1e-9))
        com = cnt >= thr[:, None]
        ncom = com.sum(1).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            cov = np.where(valid & (bs > 0), known / bs, np.nan)
            rate = np.where(valid, new / WB, np.nan)
            rec = np.where(valid & (ncom > 0), (com & A).sum(1) / ncom, np.nan)
        mc = float(np.nanmean(cov)) if np.isfinite(cov).any() else float("nan")
        mr = float(np.nanmean(rate))
        mrec = float(np.nanmean(rec)) if np.isfinite(rec).any() else float("nan")
        ok.append(bool(np.isfinite(mc) and mc >= cfg["sample_coverage_min"] and mr <= rate_max and (not np.isfinite(mrec) or mrec >= cfg["recovery_common_min"])))
    return ok


def discovery_split3(I, rng_a1, rng_boot, cfg, unit_name="fish", n_boot=None):
    rows, summ = S2.discovery_split(I, rng_a1, cfg, unit_name, n_boot=0)
    I = np.asarray(I, bool)
    N = I.shape[0]
    I = I[:, I.any(0)] if I.shape[1] else I
    k = cfg["k_successive_increments"]
    sizes = S2.informative_sizes(N)
    rate_max = cfg["new_state_rate_max_per_fish"] if unit_name == "fish" else cfg["new_state_rate_max_per_family"]
    rs = cfg["range_of_sufficient_sizes"]
    nb = rs["bootstrap_replicates"] if n_boot is None else n_boot
    if summ.get("status") != "NON_IDENTIFIABLE" and len(sizes) >= k and nb:
        mins = []
        for _ in range(nb):
            w = _weights(rng_boot, 1, N)[0]
            okb = _weighted_discovery_ok(I, w, _orders_positive_first(rng_boot, w, rs["split_resamples_per_replicate"]), cfg, rate_max)
            j = _first_sustained_upto(okb, sizes, int((w > 0).sum()) // 2, k)
            mins.append(j if j == "NA" else (sizes[j] if j is not None else None))
        summ.update(_range(mins, nb))
    summ["status_A1"] = summ.get("status", "")
    st, why = status_b0("discovery", summ["status_A1"], no_variation=bool(summ.get("no_variation_among_observed_units", False)), continuous=False)
    summ.update(status=st, status_B0_reason=why, near_constant="", target_scale="incidence of decided states")
    return rows, summ


# ---------------------------------------------------------------------------------------------- contrasts
def contrast_split3(Y, g, fam, rng, cfg, nc_cfg, n_boot=None):
    """kweave03.sufficiency2.contrast_split (unchanged numbers) + near_constant over the informative fish, the renamed
    class label and the B0 status. Adds status_A1, near_constant, modal_value_share, status_B0_reason."""
    r = S2.contrast_split(Y, g, fam, rng, cfg, n_boot=n_boot)
    Y = np.asarray(Y, float)
    g = np.asarray(g, float)
    fam = np.asarray(fam)
    inf = np.isin(fam, r["informative_families"])
    O = Y.shape[1]
    nc = [near_constant(Y[inf, j], nc_cfg) for j in range(O)] if inf.any() else [(False, float("nan"), float("nan"), 0)] * O
    r["status_A1"] = np.array(r["status"])
    r["near_constant"] = np.array([c[0] for c in nc])
    r["modal_value_share"] = np.array([c[1] for c in nc])
    r["n_fish_differing_from_modal_value"] = np.array([c[3] for c in nc])
    cls = r.get("contrast_class", np.array([""] * O))
    out = [status_b0("contrast", r["status_A1"][j], cls[j], bool(nc[j][0])) for j in range(O)]
    r["status"] = np.array([o[0] for o in out])
    r["status_B0_reason"] = np.array([o[1] for o in out])
    if "contrast_class" in r:
        r["contrast_class_A1"] = r["contrast_class"]
        r["contrast_class"] = np.array([CLASS_LABEL[c] for c in cls])
    return r
