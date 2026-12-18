"""Cross-information: interfaces, and ONE demonstration estimator (family-aware held-out explained share).

Release policy (KWeave v0.2 specification): no cross-information or power conclusion before counting, identifiability and
calibration are verified. Every table written from this module carries release_state = 'NOT FOR RELEASE'.

Circularity rule: a predictor block must not contain a count that was used to build the target. check_no_shared_words()
refuses predictor / target libraries that share reference words; shared READS cannot be excluded for two estimators taken
from the same sequencing library and are declared in the register instead.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

RELEASE_STATE = "NOT FOR RELEASE (demonstration; counting gates C11-C19 open, no calibration of record)"

INTERFACES = {
    "cross_information_matrix": "cross_information_matrix(objects_a, objects_b, values, families, register) -> CROSS_INFORMATION_MATRIX"
                                " (directional; scales: within copy, within cluster, between clusters, genome-wide)",
    "incremental_resolution": "incremental_resolution(target, blocks_in_order, families) -> INCREMENTAL_RESOLUTION_INFORMATION"
                              " (ordered increments + Shapley shares; leave-one-family-out)",
    "unique_shared": "unique_shared(target, factor_sets, families) -> UNIQUE_SHARED_EXPLANATION (technical and biological"
                     " factor sets kept apart; 'separable' = False when the sets cannot be told apart by design)",
}


def check_no_shared_words(target_words, predictor_words):
    """Raise when a predictor library shares reference words with the target library (circular agreement)."""
    t = set(target_words)
    for name, w in predictor_words.items():
        n = len(t & set(w))
        if n:
            raise ValueError(f"predictor block {name!r} shares {n} reference words with the target: circular")


def _fit_predict(Xtr, ytr, Xte):
    A = np.column_stack([np.ones(len(Xtr)), Xtr]) if Xtr.shape[1] else np.ones((len(Xtr), 1))
    B = np.column_stack([np.ones(len(Xte)), Xte]) if Xte.shape[1] else np.ones((len(Xte), 1))
    coef, *_ = np.linalg.lstsq(A, ytr, rcond=None)
    return B @ coef


def held_out_explained_share(y, blocks, cols, fam, rec):
    """Leave-one-family-out explained share of y by the predictor columns `cols` (list of block names; blocks: {name:
    (n, p) array}). y and every predictor are centred per record with the TRAINING families' record means, so the share is
    about variation among fish within a record. Share = 1 - SSE / SST, SST against the training record means (the
    prediction of the empty model). Can be negative: a held-out share is not bounded at 0."""
    sse = sst = 0.0
    X = np.column_stack([blocks[c] for c in cols]) if cols else np.zeros((len(y), 0))
    for f in np.unique(fam):
        te = fam == f
        tr = ~te
        yc = y.copy()
        Xc = X.copy()
        for r in np.unique(rec):
            m = rec == r
            mt = m & tr
            if mt.sum() == 0:
                yc[m] = np.nan
                continue
            yc[m] -= y[mt].mean()
            if X.shape[1]:
                Xc[m] -= X[mt].mean(0)
        ok_tr, ok_te = tr & np.isfinite(yc), te & np.isfinite(yc)
        pred = _fit_predict(Xc[ok_tr], yc[ok_tr], Xc[ok_te]) if cols else np.zeros(ok_te.sum())
        sse += float(((yc[ok_te] - pred) ** 2).sum())
        sst += float((yc[ok_te] ** 2).sum())
    return 1.0 - sse / sst if sst > 0 else float("nan")


def ordered_increments(y, blocks, order, fam, rec):
    out, prev = [], 0.0
    for i in range(len(order) + 1):
        v = held_out_explained_share(y, blocks, list(order[:i]), fam, rec)
        if i:
            out.append(dict(order_position=i, predictor_block_added=order[i - 1], cumulative=v, increment=v - prev))
        prev = v
    return out


def shapley_shares(y, blocks, names, fam, rec):
    """Order-independent attribution of the held-out explained share (all 2^p subsets; p <= 5)."""
    val = {}
    for k in range(len(names) + 1):
        for sub in itertools.combinations(names, k):
            val[frozenset(sub)] = held_out_explained_share(y, blocks, list(sub), fam, rec)
    p = len(names)
    out = {}
    for a in names:
        s = 0.0
        others = [x for x in names if x != a]
        for k in range(p):
            for sub in itertools.combinations(others, k):
                w = math.factorial(k) * math.factorial(p - k - 1) / math.factorial(p)
                s += w * (val[frozenset(sub) | {a}] - val[frozenset(sub)])
        out[a] = s
    return out, val


def held_out_explained_share_within_family(y, blocks, cols, fam, rec):
    """Phase A.1 variant: y and every predictor are centred per record x family (the family's own means, all fish of the
    family), then leave-one-family-out pooled slopes. Share = 1 - SSE / SST, SST = sum of squares of the centred held-out
    target. Between-family differences are removed from target and predictors, so the share is about variation among fish
    of one family within a record."""
    y = np.asarray(y, float)
    X = np.column_stack([blocks[c] for c in cols]).astype(float) if cols else np.zeros((len(y), 0))
    yc, Xc = y.copy(), X.copy()
    key = np.array([f"{r}||{f}" for r, f in zip(rec, fam)])
    for k in np.unique(key):
        m = key == k
        yc[m] -= y[m].mean()
        if X.shape[1]:
            Xc[m] -= X[m].mean(0)
    sse = sst = 0.0
    for f in np.unique(fam):
        te = fam == f
        pred = _fit_predict(Xc[~te], yc[~te], Xc[te]) if cols else np.zeros(te.sum())
        sse += float(((yc[te] - pred) ** 2).sum())
        sst += float((yc[te] ** 2).sum())
    return 1.0 - sse / sst if sst > 0 else float("nan")
