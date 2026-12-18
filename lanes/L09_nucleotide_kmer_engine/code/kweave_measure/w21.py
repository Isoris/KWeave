"""WL58 W2.1 functions (verify-defeat K1): residual tests that respect the order of the copies along the locus.

The W2 null (copies permuted over a layer) breaks adjacency, so any autocorrelation along the locus passes it. Here:
lag-1 autocorrelation of the residual; contiguous-block and circular-shift nulls for contiguous layers; AR(1)
innovations ('layer beyond an adjacency term') for non-contiguous layers; AR(1) noise as the negative control.
R is always (fish, copies) with the copies already in locus order; chain_start marks the first copy of a chromosome."""
from __future__ import annotations

import numpy as np

from . import w2 as G


def chain_starts(chrom):
    chrom = np.asarray(chrom)
    s = np.ones(len(chrom), bool)
    s[1:] = chrom[1:] != chrom[:-1]
    return s


def lag1(R, start=None):
    """Pooled lag-1 correlation along the copy order: sum r_i r_(i+1) / sum r_i^2, adjacent pairs inside a chain."""
    C = R.shape[1]
    ok = np.ones(C - 1, bool) if start is None else ~np.asarray(start)[1:]
    den = float((R ** 2).sum())
    return float((R[:, :-1] * R[:, 1:])[:, ok].sum() / den) if den > 0 else float("nan")


def lag1_null(R, start, rng, n_perm=999):
    obs = lag1(R, start)
    null = np.array([lag1(R[:, rng.permutation(R.shape[1])], start) for _ in range(n_perm)])
    return dict(lag1=obs, null_mean=float(null.mean()), null_p95=float(np.percentile(null, 95)), p_upper=float((1 + (null >= obs - 1e-12).sum()) / (n_perm + 1)), n_perm=n_perm)


def is_contiguous(member):
    """True when every item is one run of adjacent copies and no copy sits in two items."""
    if (member.sum(1) > 1).any():
        return False
    for j in range(member.shape[1]):
        idx = np.where(member[:, j])[0]
        if len(idx) and idx[-1] - idx[0] + 1 != len(idx):
            return False
    return True


def block_sizes(member):
    """Sizes of the runs in locus order (copies outside every item form runs of their own, flagged False)."""
    lab = np.where(member.any(1), member.argmax(1), -1)
    sizes, inside = [], []
    i = 0
    while i < len(lab):
        j = i
        while j + 1 < len(lab) and lab[j + 1] == lab[i]:
            j += 1
        sizes.append(j - i + 1)
        inside.append(lab[i] >= 0)
        i = j + 1
    return sizes, inside


def member_from_sizes(sizes, inside, C):
    cols, at = [], 0
    for s, k in zip(sizes, inside):
        if k:
            v = np.zeros(C, bool)
            v[at:at + s] = True
            cols.append(v)
        at += s
    return np.array(cols).T


def contiguous_nulls(R, member, rng, n_draw=999):
    """Share added by a contiguous layer against (a) contiguous blocks of the same sizes in random order and (b) all
    circular shifts of the block boundaries."""
    C = R.shape[1]
    s0, obs = G.captured(R, member)
    sizes, inside = block_sizes(member)
    a = np.empty(n_draw)
    for b in range(n_draw):
        o = rng.permutation(len(sizes))
        a[b] = G.captured(R, member_from_sizes([sizes[i] for i in o], [inside[i] for i in o], C))[1]
    base = member_from_sizes(sizes, inside, C)
    sh = np.array([G.captured(R, np.roll(base, k, axis=0))[1] for k in range(1, C)])
    return dict(share_common_to_all_copies=s0, share_added_by_layer=obs, block_sizes="/".join(str(s) for s in sizes),
                blocks_null_mean=float(a.mean()), blocks_null_p95=float(np.percentile(a, 95)), p_upper_blocks=float((1 + (a >= obs - 1e-12).sum()) / (n_draw + 1)), n_draw=n_draw,
                shift_null_mean=float(sh.mean()), shift_null_max=float(sh.max()), p_upper_shift=float((1 + (sh >= obs - 1e-12).sum()) / (len(sh) + 1)), n_shifts=len(sh))


def ar1_innovations(R, start=None, rho=None):
    """AR(1) innovations along the copy order. rho = pooled lag-1 correlation when not given. Returns (E, rho)."""
    C = R.shape[1]
    start = np.zeros(C, bool) if start is None else np.asarray(start).copy()
    start[0] = True
    rho = lag1(R, start) if rho is None else rho
    rho = float(np.clip(rho, -0.99, 0.99))
    E = R.astype(float).copy()
    i = np.where(~start)[0]
    E[:, i] = (R[:, i] - rho * R[:, i - 1]) / np.sqrt(1.0 - rho ** 2)
    return E, rho


def beyond_adjacency(R, member, start, rng, n_perm=999):
    """Layer beyond an adjacency term: the W2 statistic and copy-permutation null on the AR(1) innovations."""
    E, rho = ar1_innovations(R, start)
    out = G.captured_null(E, member, rng, n_perm)
    out["rho_adjacency"] = rho
    return out


def simulate_ar1(rng, N, C, rho, start=None):
    start = np.zeros(C, bool) if start is None else np.asarray(start).copy()
    start[0] = True
    X = np.empty((N, C))
    e = rng.normal(size=(N, C))
    for i in range(C):
        X[:, i] = e[:, i] if start[i] else rho * X[:, i - 1] + np.sqrt(1 - rho ** 2) * e[:, i]
    return X


def n_classes(D, tau):
    return int(G.components_labels(D <= tau).max() + 1)
