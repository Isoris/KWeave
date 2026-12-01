"""Vectorised form of core.measure: all pairs of one window at once (numpy), same values as the reference loop.

Window membership is a rank difference: neighbour n = focal index + d, d in -W..W without 0, valid while it stays
on the chromosome. Shared neighbours, the longest collinear chain, orientation and the position measure are
computed on the (pairs x 2W) matrices. The tests compare every column with the reference implementation.
"""
import numpy as np

from . import core


class Arrays:
    """numpy view of a core.Genome"""

    def __init__(self, G):
        self.n = len(G)
        self.lo = np.array(G.lo, dtype=np.int64)
        self.hi = np.array(G.hi, dtype=np.int64)
        self.start = np.array(G.start, dtype=np.int64)
        self.end = np.array(G.end, dtype=np.int64)
        self.strand = np.array(G.strand, dtype=np.int64)
        codes = {}
        self.og = np.array([codes.setdefault(o, len(codes) + 1) if o else 0 for o in G.og], dtype=np.int64)
        cc = {}
        self.chrom = np.array([cc.setdefault(c, len(cc)) for c in G.chrom], dtype=np.int64)


def _lis(mask, y):
    """row-wise length of the longest strictly increasing subsequence of y over the masked columns"""
    K = mask.shape[1]
    L = mask.astype(np.int64)
    for j in range(1, K):
        mj, yj = mask[:, j], y[:, j]
        best = L[:, j].copy()
        for i in range(j):
            c = mj & mask[:, i] & (y[:, i] < yj)
            np.maximum(best, np.where(c, L[:, i] + 1, 0), out=best)
        L[:, j] = best
    return L.max(1) if K else np.zeros(len(mask), np.int64)


def _dup(F, centre, W, lo, hi):
    """(pairs x 2W+1) flags: window gene whose orthogroup occurs more than once in the window; + validity"""
    d = np.arange(-W, W + 1)
    idx = centre[:, None] + d
    valid = (idx >= lo[:, None]) & (idx < hi[:, None])
    og = np.where(valid, F.og[np.where(valid, idx, 0)], 0)
    dup = np.zeros(og.shape, bool)
    for a in range(og.shape[1]):
        for b in range(a + 1, og.shape[1]):
            e = (og[:, a] > 0) & (og[:, a] == og[:, b])
            dup[:, a] |= e
            dup[:, b] |= e
    return dup


def measure_many(A, B, ai, bj, W, pa, pb, settings=None):
    """A, B = Arrays; ai, bj = index arrays (pair k = gene ai[k] of A with gene bj[k] of B); pa, pb = partner
    lists. Returns {column: array} with the columns of core.measure (span_a / span_b as span_a0, span_a1, ...)."""
    s = settings or core.SETTINGS
    ai, bj = np.asarray(ai, dtype=np.int64), np.asarray(bj, dtype=np.int64)
    pa, pb = np.asarray(pa, dtype=np.int64), np.asarray(pb, dtype=np.int64)
    N = len(ai)
    nan = np.nan
    offs = np.concatenate([np.arange(-W, 0), np.arange(1, W + 1)])
    alo, ahi = np.maximum(A.lo[ai], ai - W), np.minimum(A.hi[ai], ai + W + 1)
    blo, bhi = np.maximum(B.lo[bj], bj - W), np.minimum(B.hi[bj], bj + W + 1)
    n = ai[:, None] + offs
    va = (n >= alo[:, None]) & (n < ahi[:, None])
    nc = np.where(va, n, 0)
    p = np.where(va, pa[nc], -1)
    collide = (p >= 0) & (p == bj[:, None])
    part = (p >= 0) & ~collide
    inw = part & (p >= blo[:, None]) & (p < bhi[:, None])
    pc = np.where(inw, p, 0)
    q = bj[:, None] + offs
    vb = (q >= blo[:, None]) & (q < bhi[:, None])
    pq = np.where(vb, pb[np.where(vb, q, 0)], -1)
    n_pb = ((pq >= 0) & (pq != ai[:, None])).sum(1)
    n_pa = part.sum(1)
    shared = inw.sum(1)
    left = (inw & (offs < 0)).sum(1)
    y = np.where(inw, p - bj[:, None], 0)
    rel = np.where(inw, A.strand[nc] * B.strand[pc], 0)
    focal_rel = A.strand[ai] * B.strand[bj]
    denom = np.maximum(n_pa, n_pb)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = dict(n_left_a=ai - alo, n_right_a=ahi - 1 - ai, n_left_b=bj - blo, n_right_b=bhi - 1 - bj, n_partner_a=n_pa, n_partner_b=n_pb,
                   shared=shared, shared_left=left, shared_right=shared - left,
                   shared_frac_a=np.where(n_pa > 0, shared / np.where(n_pa > 0, n_pa, 1), nan),
                   shared_frac_b=np.where(n_pb > 0, shared / np.where(n_pb > 0, n_pb, 1), nan),
                   shared_frac=np.where(denom > 0, shared / np.where(denom > 0, denom, 1), nan), n_collide=collide.sum(1),
                   chr_end=((ai - alo < W) | (ahi - 1 - ai < W) | (bj - blo < W) | (bhi - 1 - bj < W)).astype(np.int64),
                   span_a0=A.start[alo], span_a1=A.end[ahi - 1], span_b0=B.start[blo], span_b1=B.end[bhi - 1], focal_rel=focal_rel)
    da, db = _dup(A, ai, W, A.lo[ai], A.hi[ai]), _dup(B, bj, W, B.lo[bj], B.hi[bj])
    out["tandem_a"], out["tandem_b"] = da.sum(1), db.sum(1)
    out["adjacent_tandem"] = (da[:, W - 1] | da[:, W + 1] | db[:, W - 1] | db[:, W + 1]).astype(np.int64)
    # ---- order
    two = shared >= 2
    fwd, rev = _lis(inw, y), _lis(inw, -y)
    best = np.maximum(fwd, rev)
    sh1 = np.where(shared > 0, shared, 1)
    of = best / sh1
    det = two & (fwd != rev) & (of >= s["order_min"])
    direction = np.where(~two, "undetermined", np.where(det & (fwd > rev), "forward", np.where(det, "reversed", "mixed"))).astype(object)
    side_f = (inw & ((offs < 0)[None, :] == (y < 0))).sum(1) / sh1
    side = np.where(direction == "forward", side_f, np.where(direction == "reversed", 1 - side_f, np.maximum(side_f, 1 - side_f)))
    exp = np.where(direction == "forward", 1, np.where(direction == "reversed", -1, 0))
    oad = (inw & (rel == exp[:, None])).sum(1) / sh1
    out.update(order_chain_forward=np.where(two, fwd, shared), order_chain_reversed=np.where(two, rev, shared), order_chain=np.where(two, best, shared),
               order_frac=np.where(two, of, nan), block_direction=direction, side_frac=np.where(two, side, nan),
               orient_agree_direction=np.where(two & (exp != 0), oad, nan),
               orient_agree_focal=np.where(shared > 0, (inw & (rel == focal_rel[:, None])).sum(1) / sh1, nan),
               nb_rel_same=(inw & (rel == 1)).sum(1), nb_rel_opposite=(inw & (rel == -1)).sum(1))
    # ---- position among partnered genes
    ca = np.concatenate([[0], np.cumsum(pa >= 0)])
    cb = np.concatenate([[0], np.cumsum(pb >= 0)])

    def cbp(x):
        return cb[x]

    xa = ca[nc] - ca[ai][:, None]
    yb = cbp(pc) - cbp(bj)[:, None]
    dsign = np.where(direction == "forward", 1, -1)
    v = np.where(inw, (yb - dsign[:, None] * xa).astype(float), nan)
    okd = (direction == "forward") | (direction == "reversed")
    med = np.full(N, nan)
    if okd.any():
        med[okd] = np.nanmedian(v[okd], axis=1)
    target = cbp(bj) + med
    with np.errstate(invalid="ignore"):
        other = okd & (((med != 0) & (med == np.floor(med)) & (cbp(B.lo[bj]) <= target) & (target < cbp(B.hi[bj])))
                       | ((med == 0) & (pb[bj] != ai)))
    # ---- interval between the nearest flanking anchors; immediate-neighbour agreement
    anchor = inw | collide
    ya = np.where(inw, p - bj[:, None], 0)
    Lm, Rm = anchor[:, :W], anchor[:, W:]
    hasL, hasR = Lm.any(1), Rm.any(1)
    rows = np.arange(N)
    iL = W - 1 - np.argmax(Lm[:, ::-1], axis=1)
    iR = W + np.argmax(Rm, axis=1)
    okl = np.where(hasL, dsign * ya[rows, iL] < 0, True)
    okr = np.where(hasR, dsign * ya[rows, iR] > 0, True)
    has = okd & (hasL | hasR)
    out["pos_inside_interval"] = np.where(has, (okl & okr).astype(float), nan)
    out["pos_one_sided"] = (has & ~(hasL & hasR)).astype(np.int64)
    pm = p >= 0
    PL, PR = pm[:, :W], pm[:, W:]
    hpL, hpR = PL.any(1) & okd, PR.any(1) & okd
    jL = W - 1 - np.argmax(PL[:, ::-1], axis=1)
    jR = W + np.argmax(PR, axis=1)
    pL, pR = np.where(hpL, p[rows, jL], 0), np.where(hpR, p[rows, jR], 0)
    agL = hpL & (B.chrom[pL] == B.chrom[bj]) & (cb[pL] - cb[bj] == -dsign)
    agR = hpR & (B.chrom[pR] == B.chrom[bj]) & (cb[pR] - cb[bj] == dsign)
    out["imm_agree"] = agL.astype(np.int64) + agR.astype(np.int64)
    out["imm_n"] = hpL.astype(np.int64) + hpR.astype(np.int64)
    out["pos_offset"] = np.where(okd, -med, nan) + 0.0
    out["pos_other_at_predicted"] = other.astype(np.int64)
    return out
