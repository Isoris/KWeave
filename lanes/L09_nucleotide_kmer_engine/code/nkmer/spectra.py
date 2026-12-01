"""LAYER 1 - spectra and profiles (spec 29 section 2, objects 1 and 2). No marker selection and no dosage here.

  multik_profile        sequence-to-sequence similarity at several k: distinct-set Jaccard, multiset (weighted)
                        Jaccard and the two directional containments, canonical nucleotide k-mers. The vector over k
                        is ONE description, not independent tests. k-mer sharing alone is not orthology.
  multiplicity_spectrum histogram of distinct k-mers by occurrence count (assembly or read abundance)
  joint_spectrum        2-D table assembly multiplicity x read count for one k-mer set (missing kept apart from zero)
  reference_spectrum    whole-sequence-set spectrum in hash buckets (memory-bounded); built for later production, here
                        run on synthetic sequences only
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import core


def kmer_multiset(seqs, k):
    """Sequences -> (sorted distinct canonical k-mers, occurrence counts)."""
    parts = [core.kmers_of(s, k)[0] for s in seqs]
    allk = np.concatenate(parts) if parts else np.zeros(0, core.U64)
    return np.unique(allk, return_counts=True)


def _profile_one(a, b, k):
    ka, ca = kmer_multiset([a], k)
    kb, cb = kmer_multiset([b], k)
    union = np.union1d(ka, kb)
    ia = np.zeros(union.size, np.int64)
    ib = np.zeros(union.size, np.int64)
    ia[np.searchsorted(union, ka)] = ca
    ib[np.searchsorted(union, kb)] = cb
    both = (ia > 0) & (ib > 0)
    mn, mx = np.minimum(ia, ib).sum(), np.maximum(ia, ib).sum()
    nan = float("nan")
    return dict(k=k, n_distinct_a=int(ka.size), n_distinct_b=int(kb.size), n_shared=int(both.sum()),
                jaccard_set=both.sum() / union.size if union.size else nan,
                jaccard_multiset=mn / mx if mx else nan,
                containment_a_in_b=both.sum() / ka.size if ka.size else nan,
                containment_b_in_a=both.sum() / kb.size if kb.size else nan,
                windows_a=int(ca.sum()), windows_b=int(cb.sum()))


def multik_profile(seq_a, seq_b, ks=(11, 15, 21, 25, 31), name_a="a", name_b="b") -> pd.DataFrame:
    """One row per k. windows_* = valid windows (a window with N / IUPAC gives no k-mer), so callable length is visible."""
    rows = []
    for k in ks:
        r = _profile_one(seq_a, seq_b, k)
        r.update(a=name_a, b=name_b, len_a=len(seq_a), len_b=len(seq_b))
        rows.append(r)
    cols = ["a", "b", "k", "len_a", "len_b", "windows_a", "windows_b", "n_distinct_a", "n_distinct_b", "n_shared",
            "jaccard_set", "jaccard_multiset", "containment_a_in_b", "containment_b_in_a"]
    return pd.DataFrame(rows)[cols]


def profile_matrix(named_seqs: dict, ks=(11, 15, 21, 25, 31)) -> pd.DataFrame:
    """All unordered pairs of the named sequences, long format (one row per pair and k)."""
    names = sorted(named_seqs)
    out = [multik_profile(named_seqs[a], named_seqs[b], ks, a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def multiplicity_spectrum(counts, label="") -> pd.DataFrame:
    """counts per distinct k-mer -> rows (multiplicity, n_distinct_kmers, n_occurrences). Negative / NaN = not counted
    and is reported as its own row multiplicity = -1 (missing is never zero)."""
    c = np.asarray(counts, float)
    miss = ~np.isfinite(c) | (c < 0)
    v, n = np.unique(c[~miss].astype(np.int64), return_counts=True)
    rows = [dict(label=label, multiplicity=int(a), n_distinct_kmers=int(b), n_occurrences=int(a * b)) for a, b in zip(v, n)]
    if miss.any():
        rows.append(dict(label=label, multiplicity=-1, n_distinct_kmers=int(miss.sum()), n_occurrences=0))
    return pd.DataFrame(rows, columns=["label", "multiplicity", "n_distinct_kmers", "n_occurrences"])


def joint_spectrum(ref_counts, read_counts, label="") -> pd.DataFrame:
    """Assembly multiplicity x read count for one k-mer set: rows (ref_multiplicity, read_count, n_kmers).
    read_count = -1 collects the k-mers that were not counted in the reads."""
    a = np.asarray(ref_counts, np.int64)
    r = np.asarray(read_counts, float)
    r = np.where(np.isfinite(r) & (r >= 0), r, -1).astype(np.int64)
    df = pd.DataFrame(dict(ref_multiplicity=a, read_count=r)).value_counts().rename("n_kmers").reset_index()
    df.insert(0, "label", label)
    return df.sort_values(["ref_multiplicity", "read_count"]).reset_index(drop=True)


def reference_spectrum(seq_iter_factory, k, n_buckets=64, chunk=4_000_000) -> pd.DataFrame:
    """Multiplicity spectrum of ALL canonical k-mers of a sequence set, exact, in n_buckets passes (one hash bucket in
    memory at a time). `seq_iter_factory()` must return a fresh iterator of (name, sequence) at each call.
    Cost = n_buckets passes over the sequence: for a ~1 Gb genome use an external counter instead (not installed
    here); this function exists so that the interface is the same and is tested on synthetic sequences."""
    core.check_k(k)
    total = {}
    hm, sh = core.U64(0x9E3779B97F4A7C15), core.U64(64 - 16)
    for b in range(n_buckets):
        parts = []
        for _name, seq in seq_iter_factory():
            codes = core.encode(seq)
            for s in range(0, max(1, codes.shape[0] - k + 1), chunk):
                km, ok = core.canonical_kmers(codes[s:s + chunk + k - 1], k)
                km = km[ok]
                parts.append(km[((km * hm) >> sh) % core.U64(n_buckets) == core.U64(b)])
        if not parts:
            continue
        _v, c = np.unique(np.concatenate(parts), return_counts=True)
        m, n = np.unique(c, return_counts=True)
        for a, x in zip(m, n):
            total[int(a)] = total.get(int(a), 0) + int(x)
    return pd.DataFrame([dict(label="reference", multiplicity=m, n_distinct_kmers=n, n_occurrences=m * n)
                         for m, n in sorted(total.items())],
                        columns=["label", "multiplicity", "n_distinct_kmers", "n_occurrences"])


# ------------------------------------------------------------------------------------------------ orientation (F-C07b)

def _forward_ints(seq, k):
    """Forward-strand k-mer integers of the valid windows and their start positions."""
    km, ok = core.forward_kmers(core.encode(seq), k)
    pos = np.flatnonzero(ok)
    return km[pos], pos


def signed_anchors(seq_a, seq_b, k, unique_only=True) -> pd.DataFrame:
    """Shared words of two sequences with their positions and relative strand (spec 29 section 2, object 1: the
    canonical profile is strand-independent; orientation is retained through coordinates and signed paths).
    One row per anchor: pos_a, pos_b, strand ('+' = same orientation, '-' = b reverse-complemented; pos_b is always
    the start on b's forward strand). unique_only keeps words that occur once in a and once in b (on either
    strand), so that an anchor is one position pair."""
    fa, pa = _forward_ints(seq_a, k)
    fb, pb = _forward_ints(seq_b, k)
    rows = []
    for strand, qb in (("+", fb), ("-", core.revcomp_int(fb, k) if fb.size else fb)):
        if not fa.size or not qb.size:
            continue
        ua, ia, ca = np.unique(fa, return_index=True, return_counts=True)
        ub, ib, cb = np.unique(qb, return_index=True, return_counts=True)
        common, xa, xb = np.intersect1d(ua, ub, return_indices=True)
        if unique_only:
            keep = (ca[xa] == 1) & (cb[xb] == 1)
            xa, xb = xa[keep], xb[keep]
        if xa.size:
            rows.append(pd.DataFrame(dict(pos_a=pa[ia[xa]], pos_b=pb[ib[xb]], strand=strand)))
    d = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(dict(pos_a=[], pos_b=[], strand=[]))
    if unique_only and len(d):
        # a word that is its own reverse complement, or shared on both strands, is not a unique anchor
        d = d[~d.pos_a.duplicated(keep=False)]
    return d.sort_values(["pos_a", "strand"]).reset_index(drop=True)


def signed_path(anchors: pd.DataFrame, k, max_gap=None) -> pd.DataFrame:
    """Collapse anchors into colinear blocks: consecutive anchors (by pos_a) on the same strand and the same
    diagonal (pos_b - pos_a for '+', pos_b + pos_a for '-'), at most max_gap apart (default k), form one block.
    One row per block: a_start, a_end, b_start, b_end (0-based, end exclusive), strand, n_words."""
    if anchors.empty:
        return pd.DataFrame(columns=["a_start", "a_end", "b_start", "b_end", "strand", "n_words"])
    max_gap = k if max_gap is None else max_gap
    a = anchors.sort_values(["strand", "pos_a"]).reset_index(drop=True)
    diag = np.where(a.strand == "+", a.pos_b - a.pos_a, a.pos_b + a.pos_a)
    brk = np.r_[True, (a.strand.to_numpy()[1:] != a.strand.to_numpy()[:-1]) | (diag[1:] != diag[:-1])
                | (a.pos_a.to_numpy()[1:] - a.pos_a.to_numpy()[:-1] > max_gap)]
    blk = np.cumsum(brk) - 1
    g = a.assign(blk=blk).groupby("blk")
    out = pd.DataFrame(dict(a_start=g.pos_a.min(), a_end=g.pos_a.max() + k, b_start=g.pos_b.min(), b_end=g.pos_b.max() + k,
                            strand=g.strand.first(), n_words=g.size()))
    return out.sort_values("a_start").reset_index(drop=True)


def oriented_profile(seq_a, seq_b, ks=(11, 15, 21, 25, 31), name_a="a", name_b="b") -> pd.DataFrame:
    """Orientation of the similarity at several k (beside multik_profile, which is strand-independent): distinct
    words shared in the same orientation, in the opposite orientation, and the call: '+', '-', 'mixed' (both, e.g. an
    inversion inside one of the sequences: see signed_path for the blocks) or 'none'. Also the number of colinear
    blocks per strand and the share of a covered by blocks of each strand."""
    rows = []
    for k in ks:
        fa, _pa = _forward_ints(seq_a, k)
        fb, _pb = _forward_ints(seq_b, k)
        ua = np.unique(fa)
        n_f = int(np.intersect1d(ua, np.unique(fb)).size) if fa.size and fb.size else 0
        n_r = int(np.intersect1d(ua, np.unique(core.revcomp_int(fb, k))).size) if fa.size and fb.size else 0
        path = signed_path(signed_anchors(seq_a, seq_b, k), k)
        cov = {s: int((path.a_end - path.a_start)[path.strand == s].sum()) for s in "+-"}
        tot = max(1, len(seq_a))
        if n_f == 0 and n_r == 0:
            call = "none"
        elif n_r == 0 or n_f >= 10 * n_r:
            call = "+"
        elif n_f == 0 or n_r >= 10 * n_f:
            call = "-"
        else:
            call = "mixed"
        rows.append(dict(a=name_a, b=name_b, k=k, len_a=len(seq_a), len_b=len(seq_b), n_distinct_a=int(ua.size),
                         n_shared_same_strand=n_f, n_shared_opposite_strand=n_r,
                         containment_a_in_b_same_strand=n_f / ua.size if ua.size else float("nan"),
                         containment_a_in_b_opposite_strand=n_r / ua.size if ua.size else float("nan"),
                         orientation=call, n_blocks_plus=int((path.strand == "+").sum()), n_blocks_minus=int((path.strand == "-").sum()),
                         a_covered_plus=round(cov["+"] / tot, 4), a_covered_minus=round(cov["-"] / tot, 4)))
    return pd.DataFrame(rows)
