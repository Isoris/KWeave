"""Sparse exact amino-acid k-mer profiles (k = 2..8) and pair measures.

What is measured, per k and per pair (A, B):
  n_A(w), n_B(w)        exact counts of every k-residue word w (overlapping windows, 20 standard residues).
                        A window that holds any other character (X B Z J U O * - ...) is skipped and counted.
  jaccard_set           |K(A) and K(B)| / |K(A) or K(B)|, K = the set of distinct words (copy number ignored).
  jaccard_multiset      sum_w min(n_A, n_B) / sum_w max(n_A, n_B)   (count-weighted; the "weighted Jaccard" of
                        c06_within_domain.py and of W40b common.measures).
  containment_a_in_b    C_k(A->B) = sum_w min(n_A, n_B) / sum_w n_A      (directional, count-weighted)
  containment_b_in_a    C_k(B->A) = sum_w min(n_A, n_B) / sum_w n_B
  containment_set_*     the same on distinct words: shared distinct / distinct of the named side.
The set Jaccard and the multiset Jaccard are always two separate outputs; neither replaces the other.
A k with too few valid windows on either side is NA (nan), never 0.

Proteins have one strand: there is no reverse-complement canonical form here (see sixframe.py for DNA windows).

A similarity value, a profile or a rank from this module does NOT establish orthology. It describes sequence
similarity; orthology needs independent evidence (synteny, trees, curated correspondence).
"""
from dataclasses import dataclass, field
import numpy as np

from .settings import SETTINGS

ALPHABET = SETTINGS["alphabet"]
_LUT = np.full(256, 255, np.uint8)
for _i, _a in enumerate(ALPHABET):
    _LUT[ord(_a)] = _i

MEASURES = ("jaccard_set", "jaccard_multiset", "containment_a_in_b", "containment_b_in_a",
            "containment_set_a_in_b", "containment_set_b_in_a", "containment_min", "containment_max")
_EMPTY = np.zeros(0, np.int64)


def clean_sequence(seq):
    """upper case, white space removed, terminal '*' removed (as s1_pairs_identity_jaccard.py: rstrip('*'))."""
    return "".join(str(seq).split()).upper().rstrip("*")


def encode(seq):
    """residue codes 0..19; 255 for every character outside the 20 standard residues"""
    return _LUT[np.frombuffer(seq.encode("latin-1", "replace"), np.uint8)]


def decode_kmer(code, k):
    out = []
    for _ in range(k):
        out.append(ALPHABET[code % 20])
        code //= 20
    return "".join(reversed(out))


@dataclass(frozen=True)
class KProfile:
    """sparse exact k-mer counts of one sequence at one k: sorted word codes (base 20) and their counts"""
    k: int
    n_windows: int          # len - k + 1, floored at 0
    n_valid: int            # effective windows (all k residues standard)
    n_skipped: int          # windows holding a non-standard character
    codes: np.ndarray = field(repr=False, compare=False, default_factory=lambda: _EMPTY)
    counts: np.ndarray = field(repr=False, compare=False, default_factory=lambda: _EMPTY)

    @property
    def n_distinct(self):
        return int(len(self.codes))

    def as_dict(self):
        return {decode_kmer(int(c), self.k): int(n) for c, n in zip(self.codes, self.counts)}


def kmer_profile(enc, k):
    n = len(enc) - k + 1
    if n <= 0:
        return KProfile(k, 0, 0, 0, _EMPTY, _EMPTY)
    w = np.zeros(n, np.int64)
    bad = np.zeros(n, bool)
    for j in range(k):
        col = enc[j:j + n]
        bad |= col >= 20
        w = w * 20 + np.minimum(col, 19)
    valid = w[~bad]
    if len(valid) == 0:
        return KProfile(k, n, 0, n, _EMPTY, _EMPTY)
    codes, counts = np.unique(valid, return_counts=True)
    return KProfile(k, n, int(len(valid)), int(bad.sum()), codes.astype(np.int64), counts.astype(np.int64))


def merge_kprofiles(profiles):
    """sum of several profiles of the same k (used for the pooled six-frame translation of a DNA window)"""
    profiles = list(profiles)
    k = profiles[0].k
    if any(p.k != k for p in profiles):
        raise ValueError("profiles of different k cannot be merged")
    codes = np.concatenate([p.codes for p in profiles]) if profiles else _EMPTY
    counts = np.concatenate([p.counts for p in profiles]) if profiles else _EMPTY
    if len(codes):
        u, inv = np.unique(codes, return_inverse=True)
        c = np.zeros(len(u), np.int64)
        np.add.at(c, inv, counts)
    else:
        u, c = _EMPTY, _EMPTY
    return KProfile(k, sum(p.n_windows for p in profiles), sum(p.n_valid for p in profiles),
                    sum(p.n_skipped for p in profiles), u, c)


def lowcomp_fraction(seq, w=None, thr=None):
    """share of residues covered by windows of w residues with Shannon entropy < thr bits.
    Same definition as W40b common.lowcomp_fraction (w = 12, thr = 2.2), vectorised; equal to it up to the order
    of floating-point summation."""
    w = SETTINGS["lowcomp_window"] if w is None else w
    thr = SETTINGS["lowcomp_entropy_bits"] if thr is None else thr
    n = len(seq)
    if n < w:
        return 0.0
    b = np.frombuffer(seq.encode("latin-1", "replace"), np.uint8)
    u, inv = np.unique(b, return_inverse=True)
    onehot = np.zeros((n + 1, len(u)), np.int32)
    onehot[np.arange(1, n + 1), inv] = 1
    cs = onehot.cumsum(0)
    c = cs[w:] - cs[:-w]
    p = c / float(w)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.where(c > 0, p * np.log2(p), 0.0).sum(1)
    idx = np.nonzero(h < thr)[0]
    d = np.zeros(n + 1, np.int32)
    np.add.at(d, idx, 1)
    np.add.at(d, idx + w, -1)
    return float((d.cumsum()[:n] > 0).mean())


@dataclass
class SeqProfile:
    seq_id: str
    length: int
    n_nonstandard: int
    lowcomp: float            # low-complexity share (lowcomp_fraction)
    redundancy4: float        # share of valid 4-mer windows whose word occurred before (internal repeats)
    by_k: dict = field(repr=False, default_factory=dict)


def build_profile(seq_id, seq, settings=None, clean=True):
    """profile of one protein or domain sequence at every k of the settings"""
    s = settings or SETTINGS
    seq = clean_sequence(seq) if clean else seq
    enc = encode(seq)
    by_k = {k: kmer_profile(enc, k) for k in s["ks"]}
    p4 = by_k.get(4) or kmer_profile(enc, 4)
    red = 1.0 - p4.n_distinct / p4.n_valid if p4.n_valid else float("nan")
    return SeqProfile(seq_id, len(seq), int((enc >= 20).sum()),
                      lowcomp_fraction(seq, s["lowcomp_window"], s["lowcomp_entropy_bits"]), red, by_k)


def pair_measures_k(pa, pb, settings=None):
    """measures of one pair at one k from two KProfile objects (dict; nan where not assessable)"""
    s = settings or SETTINGS
    row = dict(k=pa.k, windows_a=pa.n_windows, valid_a=pa.n_valid, skipped_a=pa.n_skipped, distinct_a=pa.n_distinct,
               windows_b=pb.n_windows, valid_b=pb.n_valid, skipped_b=pb.n_skipped, distinct_b=pb.n_distinct)
    nan = float("nan")
    lo = min(pa.n_valid, pb.n_valid)
    if lo < max(1, s["na_below_valid_windows"]):
        row.update(shared_distinct=0, sum_min=0, sum_max=pa.n_valid + pb.n_valid,
                   k_status="NA_NO_VALID_WINDOWS" if lo == 0 else "NA_TOO_FEW_WINDOWS")
        for m in MEASURES:
            row[m] = nan
        return row
    _, ia, ib = np.intersect1d(pa.codes, pb.codes, assume_unique=True, return_indices=True)
    shared = int(len(ia))
    smin = int(np.minimum(pa.counts[ia], pb.counts[ib]).sum())
    smax = pa.n_valid + pb.n_valid - smin
    union = pa.n_distinct + pb.n_distinct - shared
    cab, cba = smin / pa.n_valid, smin / pb.n_valid
    row.update(shared_distinct=shared, sum_min=smin, sum_max=smax,
               k_status="FEW_WINDOWS" if lo < s["flag_below_valid_windows"] else "assessed",
               jaccard_set=shared / union, jaccard_multiset=smin / smax,
               containment_a_in_b=cab, containment_b_in_a=cba,
               containment_set_a_in_b=shared / pa.n_distinct, containment_set_b_in_a=shared / pb.n_distinct,
               containment_min=min(cab, cba), containment_max=max(cab, cba))
    return row


@dataclass
class PairResult:
    id_a: str
    id_b: str
    len_a: int
    len_b: int
    length_ratio: float
    lowcomp_a: float
    lowcomp_b: float
    redundancy4_a: float
    redundancy4_b: float
    nonstandard_a: int
    nonstandard_b: int
    flags: tuple
    rows: list = field(repr=False, default_factory=list)   # one dict per k (pair_measures_k)

    @property
    def ks(self):
        return tuple(r["k"] for r in self.rows)

    def get(self, measure, k):
        for r in self.rows:
            if r["k"] == k:
                return r[measure]
        raise KeyError(k)

    def vector(self, measure):
        """the measure across k (nan where NA): the pair's profile"""
        return np.array([r[measure] for r in self.rows], float)

    def flat(self):
        """one flat dict: pair-level fields + '<measure>_k<k>' columns (the API record for other lanes)"""
        d = dict(seq_a=self.id_a, seq_b=self.id_b, len_a=self.len_a, len_b=self.len_b, length_ratio=self.length_ratio,
                 lowcomp_a=self.lowcomp_a, lowcomp_b=self.lowcomp_b, redundancy4_a=self.redundancy4_a,
                 redundancy4_b=self.redundancy4_b, nonstandard_a=self.nonstandard_a, nonstandard_b=self.nonstandard_b,
                 flags=";".join(self.flags) if self.flags else "none")
        for r in self.rows:
            for m in MEASURES:
                d["%s_k%d" % (m, r["k"])] = r[m]
            d["valid_a_k%d" % r["k"]] = r["valid_a"]
            d["valid_b_k%d" % r["k"]] = r["valid_b"]
        return d


def pair_flags(pa, pb, rows, settings=None):
    s = settings or SETTINGS
    f = []
    lo, hi = min(pa.length, pb.length), max(pa.length, pb.length)
    if lo < s["short_length_flag"]:
        f.append("SHORT_SEQUENCE")
    if hi and lo / hi < s["length_ratio_flag"]:
        f.append("LENGTH_RATIO_LOW")
    if pa.lowcomp >= s["lowcomp_flag_fraction"]:
        f.append("LOW_COMPLEXITY_A")
    if pb.lowcomp >= s["lowcomp_flag_fraction"]:
        f.append("LOW_COMPLEXITY_B")
    if pa.n_nonstandard or pb.n_nonstandard:
        f.append("NONSTANDARD_RESIDUES")
    na = [r["k"] for r in rows if r["k_status"].startswith("NA")]
    if na:
        f.append("NA_AT_K" + "_".join(str(k) for k in na))
    few = [r["k"] for r in rows if r["k_status"] == "FEW_WINDOWS"]
    if few:
        f.append("FEW_WINDOWS_AT_K" + "_".join(str(k) for k in few))
    return tuple(f)


def compare_profiles(pa, pb, settings=None):
    """all measures of one pair of SeqProfile objects"""
    s = settings or SETTINGS
    rows = [pair_measures_k(pa.by_k[k], pb.by_k[k], s) for k in s["ks"]]
    lo, hi = min(pa.length, pb.length), max(pa.length, pb.length)
    return PairResult(pa.seq_id, pb.seq_id, pa.length, pb.length, lo / hi if hi else float("nan"),
                      pa.lowcomp, pb.lowcomp, pa.redundancy4, pb.redundancy4, pa.n_nonstandard, pb.n_nonstandard,
                      pair_flags(pa, pb, rows, s), rows)


def compare(seq_a, seq_b, id_a="A", id_b="B", settings=None):
    """convenience: two sequences in, PairResult out"""
    s = settings or SETTINGS
    return compare_profiles(build_profile(id_a, seq_a, s), build_profile(id_b, seq_b, s), s)


class ProfileCache:
    """builds each sequence profile once"""

    def __init__(self, seqs, settings=None):
        self.seqs = seqs
        self.settings = settings or SETTINGS
        self._p = {}

    def __getitem__(self, seq_id):
        if seq_id not in self._p:
            if seq_id not in self.seqs:
                raise KeyError("sequence not found: %s" % seq_id)
            self._p[seq_id] = build_profile(seq_id, self.seqs[seq_id], self.settings)
        return self._p[seq_id]

    def pair(self, a, b):
        return compare_profiles(self[a], self[b], self.settings)
