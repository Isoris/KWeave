"""Cross-haplotype shared-word table (KWeave stage 1b of the ObjectWeave r3 plan, 17 Dec 2026) [EXPERIMENTAL].

What it measures: exact canonical words (k-mers) shared between the copies of one haplotype (Gar) and the copies of the
other haplotype (Mac) of one assembly, at copy x copy and array x array level. It measures shared sequence; it does not
decide orthology, and a word count is a count of occurrences in the assembled sequence, not a dosage.

Rules (fixed before any result was computed; SETTINGS below and SPEC.md section 13):
  * words: core.canonical_kmers (canonical = min(word, reverse complement); only A C G T, either case; a window that
    holds any other symbol (N, IUPAC) gives no word). Words are taken inside each segment of a copy's sequence basis;
    no word spans the join of two segments (a CDS word never spans an intron).
  * sequence basis per copy: `cds` (CDS segments of the model transcript), `gene_span` (the copy interval of a copy with
    a gene model), `candidate_interval` (the copy interval of a copy without a gene model). The `cds` basis and the
    interval bases are computed and written separately; `gene_span` and `candidate_interval` are both genomic intervals
    and are compared in one table with the basis of each side in its own column.
  * repeat: the soft-masking (lower case) of the reference is the repeat annotation. Nothing is masked; a word occurrence
    is "in repeat" when its window holds at least one lower-case base. A shared word of a pair is counted in
    `n_shared_in_repeat` when it is in repeat in at least one occurrence in either unit of the pair.
  * word classes, exclusive, in this order (never summed into one measure):
      family    the word occurs in >= 2 copies of the run at >= 2 distinct genomic positions on at least one haplotype;
      specific  not family, and on BOTH haplotypes every occurrence in the background lies inside one copy of the pair
                (background count == occurrences in that copy's basis sequence; the background is the whole haplotype
                genome when a reference is given (`_bg_genome`), else the copies of the run (`_bg_panel`));
      other     the remaining shared words (e.g. found elsewhere in a genome outside the run's copies).
  * multiplicity = occurrences of a word in one copy's basis sequence; coverage = share of the copy's valid bases
    covered by windows of the words in question.
  * best partner = largest Jaccard (distinct words), ties kept; reciprocal best = each is in the other's best set.
  * the best / reciprocal best partner is given three times, in separate columns: on all words (no suffix, largest
    Jaccard), on non-repeat words (`_nonrepeat`, largest Jaccard of the words without a soft-masked occurrence in the unit)
    and on specific words (`_specific`, largest number of shared specific words). A unit without such words is
    NOT_TESTABLE for that word set, with the reason; it gets no best partner.
  * missing is never 0: a copy without a testable window is NOT_TESTABLE with its reason; a testable copy without any
    shared word is NOT_FOUND ("not found among the copies of the other haplotype in this run"). An array pair in which
    one array has no testable copy is NOT_TESTABLE and its measures are missing (NA), not 0.
  * array rows carry the column `array_membership_basis`: the arrays are label-seeded [METHOD NOT YET CORRECT].
  * the same native id on both haplotypes is never evidence: such pairs carry `equal_native_id = yes {not used}`.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from . import core

U64 = np.uint64
_HMUL = U64(0x9E3779B97F4A7C15)

# ------------------------------------------------------------------------------------------------ settings (fixed in advance)
SETTINGS = dict(
    ks=(17, 21, 31),                  # fixed 17 Dec 2026 before any result: 17 most sensitive with chance genome occurrence
                                      # per word still < 1 (4^17 / 2 canonical words vs ~1e9 bp per haplotype), 21 middle,
                                      # 31 = KWeave default; reported side by side, no "best k" chosen
    bases=("cds", "gene_span"),       # gene_span also holds the candidate_interval copies (basis named per copy)
    count_cap=255,                    # background counts saturate at 255; a word at the cap is never "specific"
    shuffle_seed=20261217,            # NEG-2 dinucleotide-preserving shuffle
    coverage_ties_max=10,             # bp coverage of best partners: at most 10 tied partners per copy (else listed, not computed)
    pair_rows_max=2_000_000,          # output-size rule (see write_copy_pairs): above it, repeat-only pairs go to counts only
    heavy_cells=4096,                 # performance switch (sparse vs dense block products); does not change any number
    dense_block=2048,
    n_shards=32,                      # memory: words are processed in 32 hash shards; numbers do not depend on it
    n_scan_groups=2,                  # memory: the genome is scanned once per group of shards
    bitset_bits=29,
    scan_threads=3,                   # speed only; counts do not depend on it (tested)
)
# Pass / fail rules of the negative controls, fixed and committed on 17 Dec 2026 before the r2 tables were made. Both are the
# usual 5 % error rate, not a fitted value. The r1 numbers (chance pairs per k; a few unrelated reciprocal best arrays) were
# already known from the check of r1; no other value was tried.
CONTROL_RULES = dict(
    neg1_max_false_link_share=0.05,   # NEG-1 asks what the array table is used for: of the reciprocal best array pairs with known
                                      # labels, at most 5 % may join two arrays that have no family label in common
    neg2_max_chance_share=0.05,       # NEG-2, decoy rule: copy pairs with >= 1 shared word among the shuffled copies / among the
                                      # real copies (same copies, same k), at most 5 %
)
ARRAY_MEMBERSHIP = "label_seeded [METHOD NOT YET CORRECT]"
COPY_LEVEL_ROW = "not applicable {copy-level row}"
TOOL = "KWeave nkmer.crosshap"
MATURITY_COPY = "[EXPERIMENTAL]"
REASON_COPY = ("new code (17 Dec 2026): planted fixtures pass; not validated against an independent answer; k values and "
               "word classes are chosen settings")
MATURITY_ARRAY = "[METHOD NOT YET CORRECT]"
REASON_ARRAY = ("array tables group copies by cluster membership that is label-seeded (HOGweave catalogue clusters / family "
                "units: name hits UNION orthogroup genes); the word measures are [EXPERIMENTAL]")
UNITS_NOTE = "word counts are counts of occurrences in the assembled sequence (sequence counts), not dosage and not copy number"


# ------------------------------------------------------------------------------------------------ sequences
class FastaSource:
    """Indexed FASTA (0-based half-open fetch, case kept)."""

    def __init__(self, path):
        self.path = str(path)
        self.fai = core.read_fai(self.path)
        if self.fai is None:
            raise FileNotFoundError(f"{self.path}.fai not found: an indexed FASTA is required")

    def contigs(self):
        return {c: v[0] for c, v in self.fai.items()}

    def fetch(self, contig, start, end):
        if contig not in self.fai:
            return None
        return core.fetch(self.path, self.fai, contig, start, end)


class DictSource:
    """{contig: sequence} (fixtures)."""

    def __init__(self, seqs):
        self.seqs = {c: (s.encode() if isinstance(s, str) else bytes(s)) for c, s in seqs.items()}

    def contigs(self):
        return {c: len(s) for c, s in self.seqs.items()}

    def fetch(self, contig, start, end):
        if contig not in self.seqs:
            return None
        return self.seqs[contig][max(0, start):end]


def _contig_offsets(lengths):
    off, o = {}, 0
    for c, L in lengths.items():
        off[c] = o
        o += int(L) + 1
    return off


# ------------------------------------------------------------------------------------------------ copies
class CopySeq:
    """One copy in one basis: concatenated segment codes (separator code 4 between segments), lower-case mask,
    genomic start of each segment (global coordinate) and the offset of each segment in the concatenation."""
    __slots__ = ("codes", "lower", "seg_off", "seg_gstart", "n_bp", "n_valid", "n_lower")

    def __init__(self, parts, gstarts):
        codes, lower, off, o = [], [], [], 0
        for b in parts:
            arr = np.frombuffer(b, np.uint8)
            off.append(o)
            codes.append(core._LUT[arr])
            lower.append((arr >= 97) & (arr <= 122))
            o += arr.size + 1
            codes.append(np.array([4], np.uint8))
            lower.append(np.zeros(1, bool))
        self.codes = np.concatenate(codes) if codes else np.zeros(0, np.uint8)
        self.lower = np.concatenate(lower) if lower else np.zeros(0, bool)
        self.seg_off = np.asarray(off, np.int64)
        self.seg_gstart = np.asarray(gstarts, np.int64)
        self.n_bp = int(sum(len(b) for b in parts))
        self.n_valid = int((self.codes < 4).sum())
        self.n_lower = int((self.lower & (self.codes < 4)).sum())

    def windows(self, k):
        """(words, window index in the concatenation, in-repeat flag, global genomic position) of the valid windows."""
        km, ok = core.canonical_kmers(self.codes, k)
        idx = np.flatnonzero(ok)
        if idx.size == 0:
            e = np.zeros(0, np.int64)
            return np.zeros(0, U64), e, np.zeros(0, bool), e
        lc = np.zeros(self.lower.size + 1, np.int32)
        np.cumsum(self.lower, out=lc[1:])
        rep = (lc[idx + k] - lc[idx]) > 0
        seg = np.searchsorted(self.seg_off, idx, side="right") - 1
        gpos = self.seg_gstart[seg] + (idx - self.seg_off[seg])
        return km[idx], idx.astype(np.int64), rep, gpos


def load_sequences(copies, segments, source, bases=SETTINGS["bases"]):
    """Build CopySeq per (basis, copy row) and the basis label / NOT_TESTABLE reason of every copy.

    copies: DataFrame copy_id, haplotype, contig, start0, end, has_gene_model (yes/no) [+ any columns].
    segments: DataFrame copy_id, contig, start0, end (CDS segments; may be empty / None).
    Returns {basis: (list of CopySeq or None per copy row, list of basis label, list of reason)}."""
    lengths = source.contigs()
    goff = _contig_offsets(lengths)
    seg_by = {}
    if segments is not None and len(segments):
        for r in segments.itertuples(index=False):
            seg_by.setdefault(r.copy_id, []).append((r.contig, int(r.start0), int(r.end)))
    out = {}
    for basis in bases:
        seqs, labels, reasons = [], [], []
        for r in copies.itertuples(index=False):
            label = basis if basis == "cds" else ("gene_span" if str(r.has_gene_model) == "yes" else "candidate_interval")
            labels.append(label)
            if r.contig not in lengths:
                seqs.append(None); reasons.append(f"contig {r.contig} not in the reference")
                continue
            if basis == "cds":
                segs = sorted(seg_by.get(r.copy_id, []), key=lambda x: x[1])
                if not segs:
                    seqs.append(None); reasons.append("no CDS segment in the segment table")
                    continue
                bad = [s for s in segs if s[0] != r.contig or s[1] < int(r.start0) or s[2] > int(r.end) or s[2] <= s[1]]
                if bad:
                    seqs.append(None); reasons.append(f"{len(bad)} CDS segment(s) outside the copy interval or empty")
                    continue
            else:
                segs = [(r.contig, int(r.start0), int(r.end))]
                if int(r.end) <= int(r.start0):
                    seqs.append(None); reasons.append("empty interval")
                    continue
            parts = [source.fetch(c, s, e) for c, s, e in segs]
            cs = CopySeq(parts, [goff[c] + s for c, s, e in segs])
            seqs.append(cs)
            reasons.append("")
        out[basis] = (seqs, labels, reasons)
    return out


def testable_reason(cs, k):
    """'' when the copy has >= 1 valid window at k, else the NOT_TESTABLE reason."""
    if cs is None:
        return "no sequence"
    if cs.n_bp < k:
        return f"shorter than k ({cs.n_bp} bp < {k})"
    km, ok = core.canonical_kmers(cs.codes, k)
    if not ok.any():
        return f"no window of {k} A/C/G/T bases (unknown bases N or other symbols: {cs.n_bp - cs.n_valid} of {cs.n_bp} bp)"
    return ""


# ------------------------------------------------------------------------------------------------ hashing / shards
def _mix(w):
    with np.errstate(over="ignore"):
        return np.asarray(w, U64) * _HMUL


def shard_of(w, n_shards):
    if n_shards <= 1:
        return np.zeros(np.asarray(w).size, np.int64)
    bits = int(np.log2(n_shards))
    assert 1 << bits == n_shards, "n_shards must be a power of 2"
    return (_mix(w) >> U64(64 - bits)).astype(np.int64)


# ------------------------------------------------------------------------------------------------ background counts
def _chunk_hits(source, contig, cs, ce, k, bitset, bitset_bits, unions, n_shards):
    """Word hits of one genome chunk: {shard: (index in the union, count)} and the chunk length."""
    raw = source.fetch(contig, cs, ce)
    km, ok = core.canonical_kmers(core.encode(raw), k)
    km = km[ok]
    out = {}
    if km.size == 0:
        return out, len(raw)
    mx = _mix(km)
    b = (mx >> U64(64 - bitset_bits)).astype(np.int64)
    hit = ((bitset[b >> 3] >> (b & 7).astype(np.uint8)) & 1).astype(bool)
    km, mx = km[hit], mx[hit]
    if km.size == 0:
        return out, len(raw)
    if n_shards > 1:
        sh = (mx >> U64(64 - int(np.log2(n_shards)))).astype(np.int64)
    else:
        sh = np.zeros(km.size, np.int64)
    for s, u in unions.items():
        q = np.sort(km[sh == s])
        if q.size == 0 or u.size == 0:
            continue
        i = np.searchsorted(u, q)
        i[i >= u.size] = u.size - 1
        f = u[i] == q
        if f.any():
            out[s] = np.unique(i[f], return_counts=True)
    return out, len(raw)


def background_counts(source, hap_prefix, unions, k, cap=SETTINGS["count_cap"], chunk=2_000_000, bitset_bits=SETTINGS["bitset_bits"],
                      n_shards=SETTINGS["n_shards"], log=None, threads=SETTINGS["scan_threads"]):
    """Occurrences of every word of `unions` ({shard: sorted unique uint64}) in each haplotype genome (contigs whose
    name starts with the haplotype prefix), canonical (both strands), saturating at `cap`. Returns {hap: {shard: uint8}}.
    Chunks are scanned in `threads` threads (numpy releases the GIL); the counts do not depend on chunk or threads."""
    from concurrent.futures import ThreadPoolExecutor
    bitset = np.zeros(1 << (bitset_bits - 3), np.uint8)
    for s, u in unions.items():
        if u.size:
            b = (_mix(u) >> U64(64 - bitset_bits)).astype(np.int64)
            np.bitwise_or.at(bitset, b >> 3, (1 << (b & 7)).astype(np.uint8))
    counts = {h: {s: np.zeros(u.size, np.uint16) for s, u in unions.items()} for h in hap_prefix}
    lengths = source.contigs()
    t0 = time.time()
    n_bp = 0
    skipped = []
    jobs = []
    for contig, L in lengths.items():
        hap = [h for h, p in hap_prefix.items() if contig.startswith(p)]
        if not hap:
            skipped.append(contig)
            continue
        jobs += [(hap[0], contig, cs, min(L, cs + chunk + k - 1)) for cs in range(0, L, chunk)]
    with ThreadPoolExecutor(max_workers=max(1, int(threads))) as ex:
        for i0 in range(0, len(jobs), 4 * max(1, int(threads))):
            batch = jobs[i0:i0 + 4 * max(1, int(threads))]
            res = list(ex.map(lambda j: _chunk_hits(source, j[1], j[2], j[3], k, bitset, bitset_bits, unions, n_shards), batch))
            for (hap, contig, _cs, _ce), (hits, nb) in zip(batch, res):
                for s, (ui, c) in hits.items():
                    cc = counts[hap][s]
                    cc[ui] = np.minimum(cc[ui].astype(np.int64) + c, cap).astype(np.uint16)
                n_bp += nb
            if log and (i0 // (4 * max(1, int(threads)))) % 50 == 0:
                log(f"  background k={k}: {n_bp / 1e6:.0f} Mb ({time.time() - t0:.0f} s)")
    return {h: {s: v.astype(np.uint8) for s, v in d.items()} for h, d in counts.items()}, skipped


# ------------------------------------------------------------------------------------------------ pair products
def _csr(n_rows, n_cols, rows, cols, vals):
    from scipy import sparse
    return sparse.csr_matrix((vals, (rows, cols)), shape=(n_rows, n_cols))


def accumulate(P, g_ent, g_word, g_val, m_ent, m_word, m_val, n_words, heavy_cells=SETTINGS["heavy_cells"], block=SETTINGS["dense_block"],
               exact_float=False):
    """P[a, b] += sum over words w of g_val(a, w) * m_val(b, w). Rows are (entity, word) pairs, unique per side.
    Sparse product for words with few entity pairs, dense blocks (BLAS) for words in many entities (repeats).
    Numbers do not depend on heavy_cells / block (tested)."""
    if g_word.size == 0 or m_word.size == 0:
        return
    nG_w = np.bincount(g_word, minlength=n_words)
    nM_w = np.bincount(m_word, minlength=n_words)
    cells = nG_w.astype(np.int64) * nM_w
    heavy = cells > heavy_cells
    lg, lm = ~heavy[g_word], ~heavy[m_word]
    if lg.any() and lm.any():
        A = _csr(P.shape[0], n_words, g_ent[lg], g_word[lg], g_val[lg].astype(np.int64))
        B = _csr(P.shape[1], n_words, m_ent[lm], m_word[lm], m_val[lm].astype(np.int64))
        C = (A @ B.T).tocoo()
        if C.nnz:
            P[C.row, C.col] += C.data.astype(P.dtype)
    hw = np.flatnonzero(heavy & (cells > 0))
    if hw.size == 0:
        return
    og = np.argsort(g_word, kind="stable")
    om = np.argsort(m_word, kind="stable")
    gw_s, mw_s = g_word[og], m_word[om]
    dt = np.float64 if exact_float else np.float32
    for i0 in range(0, hw.size, block):
        blk = hw[i0:i0 + block]
        col = np.full(n_words, -1, np.int64)
        col[blk] = np.arange(blk.size)
        gs, ge = np.searchsorted(gw_s, blk, "left"), np.searchsorted(gw_s, blk, "right")
        ms, me = np.searchsorted(mw_s, blk, "left"), np.searchsorted(mw_s, blk, "right")
        gr = og[_ranges(gs, ge)]
        mr = om[_ranges(ms, me)]
        Gd = np.zeros((P.shape[0], blk.size), dt)
        Md = np.zeros((P.shape[1], blk.size), dt)
        Gd[g_ent[gr], col[g_word[gr]]] = g_val[gr]
        Md[m_ent[mr], col[m_word[mr]]] = m_val[mr]
        P += np.rint(Gd @ Md.T).astype(P.dtype)


def _ranges(starts, ends):
    n = ends - starts
    tot = int(n.sum())
    if tot == 0:
        return np.zeros(0, np.int64)
    rep = np.repeat(starts - np.r_[0, np.cumsum(n)[:-1]], n)
    return np.arange(tot) + rep


# ------------------------------------------------------------------------------------------------ dinucleotide shuffle
def dinucleotide_shuffle(codes, rng):
    """Shuffle a code array (0-3 = bases, >3 = not a base, kept in place) so that every run of bases keeps its exact
    dinucleotide counts, first and last base (Altschul-Erickson / Euler-path shuffle)."""
    out = codes.copy()
    bad = np.flatnonzero(codes > 3)
    bounds = np.r_[-1, bad, codes.size]
    for a, b in zip(bounds[:-1] + 1, bounds[1:]):
        if b - a >= 3:
            out[a:b] = _euler_shuffle(codes[a:b], rng)
    return out


def _euler_shuffle(s, rng):
    s = np.asarray(s, np.uint8)
    n = s.size
    last = int(s[-1])
    edges = [s[1:][s[:-1] == v].copy() for v in range(4)]
    present = [v for v in range(4) if edges[v].size]
    for _ in range(1000):
        last_edge = {v: int(rng.integers(edges[v].size)) for v in present if v != last}
        ok = True
        for v in last_edge:
            seen, u = set(), v
            while u != last:
                if u in seen or u not in last_edge:
                    ok = False
                    break
                seen.add(u)
                u = int(edges[u][last_edge[u]])
            if not ok:
                break
        if ok:
            break
    else:                                  # pragma: no cover (practically unreachable)
        return s.copy()
    lists = []
    for v in range(4):
        e = edges[v]
        if v in last_edge:
            j = last_edge[v]
            rest = np.delete(e, j)
            rng.shuffle(rest)
            lists.append(np.append(rest, e[j]).tolist())
        else:
            e2 = e.copy()
            rng.shuffle(e2)
            lists.append(e2.tolist())
    out = [int(s[0])]
    ptr = [0, 0, 0, 0]
    u = int(s[0])
    for _ in range(n - 1):
        nx = lists[u][ptr[u]]
        ptr[u] += 1
        out.append(nx)
        u = nx
    return np.asarray(out, np.uint8)


def dinucleotide_counts(codes):
    c = np.asarray(codes, np.int64)
    ok = (c[:-1] < 4) & (c[1:] < 4)
    return np.bincount(c[:-1][ok] * 4 + c[1:][ok], minlength=16)


# ------------------------------------------------------------------------------------------------ the engine
class CrossHap:
    """Copy x copy and array x array shared words of one basis at one k.

    copies: DataFrame (row order = entity order) with copy_id, haplotype, native_id, contig, start0, end, strand.
    seqs: list of CopySeq or None (aligned to copies) for this basis; labels: basis label per copy.
    arrays: DataFrame cluster_id, haplotype, copy_id (membership); hap_a / hap_b: the two haplotype names (rows / columns).
    background: {hap: {shard: uint8 counts}} with `unions` ({shard: sorted words}), or None (panel background)."""

    def __init__(self, copies, seqs, labels, reasons, arrays, k, hap_a="Gar", hap_b="Mac", n_shards=SETTINGS["n_shards"], minimal=False):
        self.minimal = minimal                          # NEG-2: only the 'all' products
        self.copies = copies.reset_index(drop=True)
        self.seqs, self.labels, self.k = seqs, labels, int(k)
        self.hap_a, self.hap_b = hap_a, hap_b
        self.n_shards = n_shards
        hap = self.copies["haplotype"].to_numpy()
        self.reason = [reasons[i] or testable_reason(seqs[i], self.k) for i in range(len(seqs))]
        self.testable = np.array([r == "" for r in self.reason])
        self.ia = np.flatnonzero(hap == hap_a)          # global copy index of the rows of side a
        self.ib = np.flatnonzero(hap == hap_b)
        self.loc = np.full(len(self.copies), -1, np.int64)
        self.loc[self.ia] = np.arange(self.ia.size)
        self.loc[self.ib] = np.arange(self.ib.size)
        self.side = np.where(hap == hap_a, 0, np.where(hap == hap_b, 1, -1))
        # window flag arrays (coverage): one uint8 per position of the concatenation of each copy
        self.flag_off = np.zeros(len(seqs) + 1, np.int64)
        for i, cs in enumerate(seqs):
            self.flag_off[i + 1] = self.flag_off[i] + (cs.codes.size if cs is not None else 0)
        self.flags = np.zeros(int(self.flag_off[-1]), np.uint8)
        # arrays
        self.membership = arrays[["cluster_id", "copy_id"]].copy()      # whole table: family labels carried by a copy
        arrays = arrays[arrays["copy_id"].isin(set(self.copies["copy_id"]))].copy()
        idx_of = {c: i for i, c in enumerate(self.copies["copy_id"])}
        arrays["ci"] = arrays["copy_id"].map(idx_of)
        self.arr_ids = {}
        self.arr_members = {}
        for s, h in ((0, hap_a), (1, hap_b)):
            sub = arrays[arrays["haplotype"] == h]
            ids = sorted(sub["cluster_id"].unique())
            self.arr_ids[s] = ids
            pos = {c: j for j, c in enumerate(ids)}
            self.arr_members[s] = (sub["cluster_id"].map(pos).to_numpy(np.int64), self.loc[sub["ci"].to_numpy(np.int64)])
        nA, nB = self.ia.size, self.ib.size
        self.P = {n: np.zeros((nA, nB), np.int32) for n in (("all",) if minimal else ("all", "nonrep", "occ_a", "occ_b", "spec", "nonfam"))}
        na_arr, nb_arr = len(self.arr_ids[0]), len(self.arr_ids[1])
        self.Q = {n: np.zeros((na_arr, nb_arr), np.int64) for n in ("all", "nonrep", "spec", "other")}
        cnt = ("n_windows", "n_words", "n_words_multi", "max_multiplicity", "n_words_in_repeat", "n_words_specific_own", "n_words_family_own",
               "n_words_in_other_genome", "n_words_in_other_panel", "n_words_specific_shared", "n_words_family_shared", "n_words_other_shared")
        self.C = {n: np.zeros(len(self.copies), np.int64) for n in cnt}
        self.A = {s: {n: np.zeros(len(self.arr_ids[s]), np.int64) for n in ("n_words", "n_words_in_repeat", "n_words_specific_shared",
                                                                            "n_words_family_shared", "n_words_other_shared",
                                                                            "n_words_in_other_panel")} for s in (0, 1)}
        self.background_name = None
        self.timings = {}

    # -------------------------------------------------------------- words of one shard
    _SPILL = (("c", np.int32), ("w", U64), ("g", np.int64), ("r", np.bool_), ("i", np.int64))

    def spill(self, folder, seqs=None):
        """Compute the windows of every copy once and write them, split by shard, to binary files in `folder`
        (temporary); shard_records then reads one shard instead of recomputing every copy (memory and time only)."""
        seqs = self.seqs if seqs is None else seqs
        os.makedirs(folder, exist_ok=True)
        n = self.n_shards
        fh = {(s, f): open(os.path.join(folder, f"s{s}_{f}.bin"), "wb") for s in range(n) for f, _d in self._SPILL}
        try:
            for i, cs in enumerate(seqs):
                if cs is None or not self.testable[i] or self.side[i] < 0:
                    continue
                w, idx, rep, gpos = cs.windows(self.k)
                self.C["n_windows"][i] = w.size
                sh = shard_of(w, n)
                o = np.argsort(sh, kind="stable")
                cuts = np.r_[0, np.cumsum(np.bincount(sh, minlength=n))]
                cols = dict(c=np.full(w.size, i, np.int32)[o], w=w[o], g=gpos[o], r=rep[o], i=(idx + self.flag_off[i])[o])
                for s in range(n):
                    if cuts[s + 1] > cuts[s]:
                        for f, d in self._SPILL:
                            fh[(s, f)].write(np.ascontiguousarray(cols[f][cuts[s]:cuts[s + 1]], dtype=d).tobytes())
        finally:
            for h in fh.values():
                h.close()
        self.spill_dir = folder

    def shard_records(self, shard, seqs=None):
        if getattr(self, "spill_dir", None) and seqs is None:
            r = {f: np.fromfile(os.path.join(self.spill_dir, f"s{shard}_{f}.bin"), dtype=d) for f, d in self._SPILL}
            return r["c"].astype(np.int64), r["w"], r["g"], r["r"], r["i"]
        seqs = self.seqs if seqs is None else seqs
        cw, ww, gp, rp, wi = [], [], [], [], []
        for i, cs in enumerate(seqs):
            if cs is None or not self.testable[i] or self.side[i] < 0:
                continue
            w, idx, rep, gpos = cs.windows(self.k)
            if self.n_shards > 1:
                m = shard_of(w, self.n_shards) == shard
                w, idx, rep, gpos = w[m], idx[m], rep[m], gpos[m]
            cw.append(np.full(w.size, i, np.int64)); ww.append(w); gp.append(gpos); rp.append(rep); wi.append(idx + self.flag_off[i])
        if not ww:
            z = np.zeros(0, np.int64)
            return z, np.zeros(0, U64), z, np.zeros(0, bool), z
        return np.concatenate(cw), np.concatenate(ww), np.concatenate(gp), np.concatenate(rp), np.concatenate(wi)

    def shard_union(self, shard, seqs=None):
        _c, w, _g, _r, _i = self.shard_records(shard, seqs)
        return np.unique(w)

    def count_windows(self):
        for i, cs in enumerate(self.seqs):
            if cs is not None and self.testable[i]:
                km, ok = core.canonical_kmers(cs.codes, self.k)
                self.C["n_windows"][i] = int(ok.sum())

    # -------------------------------------------------------------- process one shard
    def process_shard(self, shard, background=None, union=None, seqs=None, cap=SETTINGS["count_cap"]):
        t0 = time.time()
        rc, rw, rg, rr, ri = self.shard_records(shard, seqs)
        if rw.size == 0:
            return
        # (copy, word) table
        o = np.lexsort((rc, rw))
        rc, rw, rg, rr, ri = rc[o], rw[o], rg[o], rr[o], ri[o]
        words, wid = np.unique(rw, return_inverse=True)
        nW = words.size
        key_new = np.r_[True, (wid[1:] != wid[:-1]) | (rc[1:] != rc[:-1])]
        grp = np.cumsum(key_new) - 1
        cw_w = wid[key_new]
        cw_c = rc[key_new]
        cw_mult = np.bincount(grp)
        cw_rep = np.bincount(grp, weights=rr).astype(np.int64) > 0
        cw_side = self.side[cw_c]
        # per word per side: copies, distinct positions
        ncop = [np.bincount(cw_w[cw_side == s], minlength=nW) for s in (0, 1)]
        rside = self.side[rc]
        nloc = []
        gmax = int(rg.max()) + 1 if rg.size else 1
        for s in (0, 1):
            m = rside == s
            wg = np.unique(wid[m].astype(np.int64) * gmax + rg[m]) // gmax if m.any() else np.zeros(0, np.int64)
            nloc.append(np.bincount(wg, minlength=nW))
        family = ((ncop[0] >= 2) & (nloc[0] >= 2)) | ((ncop[1] >= 2) & (nloc[1] >= 2))
        # background counts per word per side
        bg = []
        for s, h in ((0, self.hap_a), (1, self.hap_b)):
            if background is not None:
                u = union
                i = np.searchsorted(u, words)
                i[i >= u.size] = max(u.size - 1, 0)
                found = u[i] == words if u.size else np.zeros(nW, bool)
                if not found.all():
                    raise RuntimeError(f"{(~found).sum()} words of shard {shard} are not in the background union")
                bg.append(background[h][i].astype(np.int64))
            else:
                bg.append(np.minimum(nloc[s], cap))       # panel background: distinct positions in the run's copies
        # specific (copy, word): every background occurrence on its side lies in this copy
        cw_spec = (bg[0][cw_w] * (cw_side == 0) + bg[1][cw_w] * (cw_side == 1) == cw_mult) & (cw_mult < cap)
        in_a = ncop[0] > 0
        in_b = ncop[1] > 0
        shared = in_a & in_b
        # word-level specific on a side: some copy holds every occurrence
        spec_side = [np.zeros(nW, bool), np.zeros(nW, bool)]
        for s in (0, 1):
            m = (cw_side == s) & cw_spec
            spec_side[s][cw_w[m]] = True
        cls_spec = shared & ~family & spec_side[0] & spec_side[1]
        cls_other = shared & ~family & ~cls_spec
        cls_family = shared & family
        # ---- per-copy counts
        C = self.C
        np.add.at(C["n_words"], cw_c, 1)
        np.add.at(C["n_words_multi"], cw_c, (cw_mult > 1).astype(np.int64))
        np.maximum.at(C["max_multiplicity"], cw_c, cw_mult)
        np.add.at(C["n_words_in_repeat"], cw_c, cw_rep.astype(np.int64))
        np.add.at(C["n_words_specific_own"], cw_c, (cw_spec & ~family[cw_w]).astype(np.int64))
        np.add.at(C["n_words_family_own"], cw_c, family[cw_w].astype(np.int64))
        other_bg = np.where(cw_side == 0, bg[1][cw_w], bg[0][cw_w])
        other_panel = np.where(cw_side == 0, in_b[cw_w], in_a[cw_w])
        np.add.at(C["n_words_in_other_genome"], cw_c, (other_bg > 0).astype(np.int64))
        np.add.at(C["n_words_in_other_panel"], cw_c, other_panel.astype(np.int64))
        spec_c = cls_spec[cw_w] & cw_spec                 # this copy holds every occurrence of its side
        fam_c = cls_family[cw_w]
        np.add.at(C["n_words_specific_shared"], cw_c, spec_c.astype(np.int64))
        np.add.at(C["n_words_family_shared"], cw_c, fam_c.astype(np.int64))
        np.add.at(C["n_words_other_shared"], cw_c, (shared[cw_w] & ~fam_c & ~spec_c).astype(np.int64))
        # coverage flags of windows: bit 0 = word in a copy of the other haplotype; bit 1 = word in the other genome
        r_other_panel = np.where(rside == 0, in_b[wid], in_a[wid])
        r_other_bg = np.where(rside == 0, bg[1][wid], bg[0][wid]) > 0
        self.flags[ri[r_other_panel]] |= 1
        self.flags[ri[r_other_bg]] |= 2
        # ---- copy pair products (only shared words)
        keep = shared[cw_w]
        ga = keep & (cw_side == 0)
        gb = keep & (cw_side == 1)
        ae, aw, am, arp = self.loc[cw_c[ga]], cw_w[ga], cw_mult[ga], cw_rep[ga]
        be, bw, bm, brp = self.loc[cw_c[gb]], cw_w[gb], cw_mult[gb], cw_rep[gb]
        one_a, one_b = np.ones(ae.size, np.int64), np.ones(be.size, np.int64)
        accumulate(self.P["all"], ae, aw, one_a, be, bw, one_b, nW)
        if not self.minimal:
            accumulate(self.P["occ_a"], ae, aw, am, be, bw, one_b, nW, exact_float=True)
            accumulate(self.P["occ_b"], ae, aw, one_a, be, bw, bm, nW, exact_float=True)
            na, nb = ~arp, ~brp
            accumulate(self.P["nonrep"], ae[na], aw[na], one_a[na], be[nb], bw[nb], one_b[nb], nW)
            sa, sb = cls_spec[aw], cls_spec[bw]
            # a specific shared word of a pair: the copy on each side must hold every occurrence of its side
            cs_a = cw_spec[ga]
            cs_b = cw_spec[gb]
            accumulate(self.P["spec"], ae[sa & cs_a], aw[sa & cs_a], one_a[sa & cs_a], be[sb & cs_b], bw[sb & cs_b], one_b[sb & cs_b], nW)
            # non-family shared words (few copies per word); other = nonfam - spec, family = all - nonfam (pair level)
            oa, ob = ~family[aw], ~family[bw]
            accumulate(self.P["nonfam"], ae[oa], aw[oa], one_a[oa], be[ob], bw[ob], one_b[ob], nW)
        # ---- arrays: (array, word) union, each copy counted once
        for s in (0, 1):
            a_arr, a_copy = self.arr_members[s]
            if a_arr.size == 0:
                continue
            m = cw_side == s
            # expand (copy, word) rows of this side to arrays
            lc = self.loc[cw_c[m]]
            wv = cw_w[m]
            rpv = cw_rep[m]
            order = np.argsort(a_copy, kind="stable")
            ac_s, aa_s = a_copy[order], a_arr[order]
            st, en = np.searchsorted(ac_s, lc, "left"), np.searchsorted(ac_s, lc, "right")
            rows = np.repeat(np.arange(lc.size), en - st)
            arr = aa_s[_ranges(st, en)]
            aw_ = wv[rows]
            ar_ = rpv[rows]
            key = arr.astype(np.int64) * nW + aw_
            uk, inv = np.unique(key, return_inverse=True)
            u_arr, u_w = uk // nW, uk % nW
            u_rep = np.bincount(inv, weights=ar_).astype(np.int64) > 0 if inv.size else np.zeros(0, bool)
            A = self.A[s]
            np.add.at(A["n_words"], u_arr, 1)
            np.add.at(A["n_words_in_repeat"], u_arr, u_rep.astype(np.int64))
            np.add.at(A["n_words_specific_shared"], u_arr, cls_spec[u_w].astype(np.int64))
            np.add.at(A["n_words_family_shared"], u_arr, cls_family[u_w].astype(np.int64))
            np.add.at(A["n_words_other_shared"], u_arr, cls_other[u_w].astype(np.int64))
            np.add.at(A["n_words_in_other_panel"], u_arr, (in_b if s == 0 else in_a)[u_w].astype(np.int64))
            if s == 0:
                arA = (u_arr, u_w, u_rep)
            else:
                arB = (u_arr, u_w, u_rep)
        if self.arr_members[0][0].size and self.arr_members[1][0].size:
            (xa, xw, xr), (ya, yw, yr) = arA, arB
            ka, kb = shared[xw], shared[yw]
            xa, xw, xr, ya, yw, yr = xa[ka], xw[ka], xr[ka], ya[kb], yw[kb], yr[kb]
            oa1, ob1 = np.ones(xa.size, np.int64), np.ones(ya.size, np.int64)
            accumulate(self.Q["all"], xa, xw, oa1, ya, yw, ob1, nW)
            if not self.minimal:
                accumulate(self.Q["nonrep"], xa[~xr], xw[~xr], oa1[~xr], ya[~yr], yw[~yr], ob1[~yr], nW)
                # array-level classes are word-level: specific on both sides (one copy each holds every occurrence)
                sa_, sb_ = cls_spec[xw], cls_spec[yw]
                accumulate(self.Q["spec"], xa[sa_], xw[sa_], oa1[sa_], ya[sb_], yw[sb_], ob1[sb_], nW)
                oa_, ob_ = cls_other[xw], cls_other[yw]
                accumulate(self.Q["other"], xa[oa_], xw[oa_], oa1[oa_], ya[ob_], yw[ob_], ob1[ob_], nW)
        self.timings[shard] = time.time() - t0

    # -------------------------------------------------------------- finish
    def coverage_of_flags(self, i, bit):
        cs = self.seqs[i]
        if cs is None or not self.testable[i]:
            return np.nan
        f = (self.flags[self.flag_off[i]:self.flag_off[i + 1]] & bit) > 0
        return _window_cover(f, self.k, cs.codes) / cs.n_valid if cs.n_valid else np.nan


def _window_cover(start_flags, k, codes):
    """Number of bases covered by windows [i, i+k) whose start flag is set."""
    n = codes.size
    d = np.zeros(n + 1, np.int64)
    st = np.flatnonzero(start_flags)
    if st.size == 0:
        return 0
    np.add.at(d, st, 1)
    np.add.at(d, np.minimum(st + k, n), -1)
    return int((np.cumsum(d[:-1]) > 0).sum())


def pair_coverage(cs_a, cs_b, k):
    """(bp of a covered by words shared with b) / valid bp of a, and the same for b."""
    wa, ia, _r, _g = cs_a.windows(k)
    wb, ib, _r2, _g2 = cs_b.windows(k)
    fa = np.zeros(cs_a.codes.size, bool)
    fb = np.zeros(cs_b.codes.size, bool)
    fa[ia[np.isin(wa, wb)]] = True
    fb[ib[np.isin(wb, wa)]] = True
    return _window_cover(fa, k, cs_a.codes) / cs_a.n_valid, _window_cover(fb, k, cs_b.codes) / cs_b.n_valid


# ------------------------------------------------------------------------------------------------ best partners
def best_sets(S, n_a, n_b, testable_a, testable_b):
    """Jaccard matrix from shared counts S (a x b) and word counts; best partner set per row and per column (ties kept,
    only where the best Jaccard is > 0). J is NaN (missing, not 0) in the rows / columns of units that are not testable.
    Returns (J, best_row: list of arrays, best_col: list of arrays)."""
    S = S.astype(np.float64)
    U = n_a[:, None].astype(np.float64) + n_b[None, :] - S
    with np.errstate(divide="ignore", invalid="ignore"):
        J = np.where(U > 0, S / U, 0.0)
    J[~testable_a, :] = 0.0
    J[:, ~testable_b] = 0.0
    best_row, best_col = [], []
    mr = J.max(axis=1) if J.shape[1] else np.zeros(J.shape[0])
    mc = J.max(axis=0) if J.shape[0] else np.zeros(J.shape[1])
    for i in range(J.shape[0]):
        best_row.append(np.flatnonzero(J[i] == mr[i]) if mr[i] > 0 else np.zeros(0, np.int64))
    for j in range(J.shape[1]):
        best_col.append(np.flatnonzero(J[:, j] == mc[j]) if mc[j] > 0 else np.zeros(0, np.int64))
    J[~testable_a, :] = np.nan
    J[:, ~testable_b] = np.nan
    return J, best_row, best_col


def best_by_count(S, testable_a, testable_b):
    """Largest count per row / column (ties kept; only > 0)."""
    S = S.astype(np.int64).copy()
    S[~testable_a, :] = 0
    S[:, ~testable_b] = 0
    mr = S.max(axis=1) if S.shape[1] else np.zeros(S.shape[0], np.int64)
    mc = S.max(axis=0) if S.shape[0] else np.zeros(S.shape[1], np.int64)
    br = [np.flatnonzero(S[i] == mr[i]) if mr[i] > 0 else np.zeros(0, np.int64) for i in range(S.shape[0])]
    bc = [np.flatnonzero(S[:, j] == mc[j]) if mc[j] > 0 else np.zeros(0, np.int64) for j in range(S.shape[1])]
    return br, bc


WORD_SETS = ("all", "nonrepeat", "specific")
WORD_SET_TEXT = {"nonrepeat": "word outside soft-masked repeat", "specific": "specific word"}
COPY_FLAGS = ("mac_is_best_of_gar", "gar_is_best_of_mac", "reciprocal_best")
ARRAY_FLAGS = ("mac_is_best_array_of_gar", "gar_is_best_array_of_mac", "reciprocal_best_array")


class WordSetBest:
    """Best and reciprocal best partners of one word set, from the list of unit pairs with their shared words.

    pi, pj: row (Gar) and column (Mac) index per pair; shared: shared words of this set; n_a, n_b: words of this set per
    unit; ta, tb: the unit has >= 1 word of this set. rule: 'jaccard' or 'count'. Ties are kept (n_ties_*)."""

    def __init__(self, name, pi, pj, shared, n_a, n_b, ta, tb, rule="jaccard"):
        self.name, self.rule = name, rule
        self.pi, self.pj = np.asarray(pi, np.int64), np.asarray(pj, np.int64)
        self.shared = np.asarray(shared, np.int64)
        self.n_a, self.n_b = np.asarray(n_a, np.int64), np.asarray(n_b, np.int64)
        self.ta, self.tb = np.asarray(ta, bool), np.asarray(tb, bool)
        self.testable = self.ta[self.pi] & self.tb[self.pj]
        self.found = self.testable & (self.shared > 0)
        if rule == "jaccard":
            u = self.n_a[self.pi].astype(np.float64) + self.n_b[self.pj] - self.shared
            self.score = np.where(self.found, self.shared / np.maximum(u, 1.0), 0.0)
        else:
            self.score = np.where(self.found, self.shared, 0).astype(np.float64)
        f = self.found
        self.max_a, self.max_b = np.zeros(self.ta.size), np.zeros(self.tb.size)
        np.maximum.at(self.max_a, self.pi[f], self.score[f])
        np.maximum.at(self.max_b, self.pj[f], self.score[f])
        self.best_of_a = f & (self.score == self.max_a[self.pi])
        self.best_of_b = f & (self.score == self.max_b[self.pj])
        self.reciprocal = self.best_of_a & self.best_of_b
        self.n_ties_a = np.bincount(self.pi[self.best_of_a], minlength=self.ta.size)
        self.n_ties_b = np.bincount(self.pj[self.best_of_b], minlength=self.tb.size)

    def pair_columns(self, rows, word, names):
        """Columns of the pair rows `rows` (index array). word: text of the word set; names: column names (mac best of gar,
        gar best of mac, reciprocal best). A pair with a unit without such words gets NA and NOT_TESTABLE."""
        a, b, t = self.pi[rows], self.pj[rows], self.testable[rows]
        sfx = "_" + self.name
        out = {}
        if self.rule == "jaccard":
            out["jaccard" + sfx] = np.where(t, self.score[rows], np.nan)
        for n, m in zip(names, (self.best_of_a, self.best_of_b, self.reciprocal)):
            out[n + sfx] = np.where(t, np.where(m[rows], "yes", "no"), None)
        ba, bb = self.best_of_a[rows], self.best_of_b[rows]
        ta_, tb_ = np.where(ba, self.n_ties_a[a], 0), np.where(bb, self.n_ties_b[b], 0)
        tie = np.full(len(a), None, object)
        tie[ba | bb] = "no"
        for i in np.flatnonzero((ta_ > 1) | (tb_ > 1)):
            txt = ([f"{ta_[i]} Mac units tied for the Gar unit"] if ta_[i] > 1 else []) + ([f"{tb_[i]} Gar units tied for the Mac unit"] if tb_[i] > 1 else [])
            tie[i] = "yes {" + "; ".join(txt) + "}"
        out["best_tie" + sfx] = tie
        na, nb = ~self.ta[a], ~self.tb[b]
        st = np.where(self.found[rows], "SHARED_WORDS_FOUND", "NOT_FOUND").astype(object)
        st[na & ~nb] = "NOT_TESTABLE {no %s in the Gar unit}" % word
        st[nb & ~na] = "NOT_TESTABLE {no %s in the Mac unit}" % word
        st[na & nb] = "NOT_TESTABLE {no %s in either unit}" % word
        out["state" + sfx] = st
        return out

    def unit_columns(self, side, ids_other, word, unit_word, reason):
        """Columns per unit of one side (0 = Gar, 1 = Mac): partner ids, score, ties, reciprocal, state and reason.
        reason: the unit's own NOT_TESTABLE reason ('' when it is testable on all words)."""
        own, oth = (self.pi, self.pj) if side == 0 else (self.pj, self.pi)
        best = self.best_of_a if side == 0 else self.best_of_b
        t, mx, nt = (self.ta, self.max_a, self.n_ties_a) if side == 0 else (self.tb, self.max_b, self.n_ties_b)
        r = np.flatnonzero(best)
        r = r[np.lexsort((oth[r], own[r]))]
        cut = np.searchsorted(own[r], np.arange(t.size + 1))
        rec = np.zeros(t.size, bool)
        rec[own[self.reciprocal]] = True
        sfx = "_" + self.name
        rows = []
        for i in range(t.size):
            if not t[i]:
                rows.append({"state" + sfx: "NOT_TESTABLE", "state_reason" + sfx: reason[i] or f"no {word} in this {unit_word}"})
                continue
            b = oth[r[cut[i]:cut[i + 1]]]
            d = {"n_best_ties" + sfx: int(nt[i]), "best_is_reciprocal" + sfx: "yes" if rec[i] else "no",
                 "state" + sfx: "SHARED_WORDS_FOUND" if b.size else "NOT_FOUND",
                 "state_reason" + sfx: "" if b.size else f"no shared {word} found with any {unit_word} of the other haplotype in this run"}
            if self.rule == "jaccard":
                d["best_partner" + sfx] = _ids(ids_other, b, 20) if b.size else f"none {{no shared {word} found}}"
                d["best_jaccard" + sfx] = float(mx[i]) if b.size else np.nan
            rows.append(d)
        cols = (["best_partner" + sfx, "best_jaccard" + sfx] if self.rule == "jaccard" else []) + [
            c + sfx for c in ("n_best_ties", "best_is_reciprocal", "state", "state_reason")]
        f = pd.DataFrame(rows, columns=cols)
        f["n_best_ties" + sfx] = f["n_best_ties" + sfx].astype("Int64")
        return f


def word_sets(pi, pj, shared, nonrep, spec, n_a, n_b, rep_a, rep_b, spec_a, spec_b, ta, tb):
    """{word set: WordSetBest}. spec_a / spec_b: specific words per unit (only used as: is there any)."""
    nra, nrb = np.where(ta, n_a - rep_a, 0), np.where(tb, n_b - rep_b, 0)
    return {"all": WordSetBest("all", pi, pj, shared, n_a, n_b, ta, tb),
            "nonrepeat": WordSetBest("nonrepeat", pi, pj, nonrep, nra, nrb, nra > 0, nrb > 0),
            "specific": WordSetBest("specific", pi, pj, spec, spec_a, spec_b, ta & (spec_a > 0), tb & (spec_b > 0), rule="count")}


def restricted_pair_columns(ws, rows, names):
    out = {}
    for w in ("nonrepeat", "specific"):
        out.update(ws[w].pair_columns(rows, WORD_SET_TEXT[w], names))
    return out


def restricted_unit_columns(ws, ids_a, ids_b, reason_a, reason_b, unit_word):
    """Unit columns of the non-repeat and specific word sets, Gar units first, then Mac units (the order of the tables)."""
    parts = []
    for side, oth, reason in ((0, ids_b, reason_a), (1, ids_a, reason_b)):
        t, n = (ws["all"].ta, ws["nonrepeat"].n_a) if side == 0 else (ws["all"].tb, ws["nonrepeat"].n_b)
        nn = pd.Series(n, dtype="Int64")
        nn[~t] = pd.NA
        parts.append(pd.concat([pd.DataFrame({"n_words_nonrepeat": nn})]
                               + [ws[w].unit_columns(side, oth, WORD_SET_TEXT[w], unit_word, reason) for w in ("nonrepeat", "specific")], axis=1))
    return pd.concat(parts, ignore_index=True)


def finish_array_pairs(ap, t_a, t_b, aws):
    """State, reason and the restricted best columns of the array-pair rows. A pair in which one array has no testable
    copy is NOT_TESTABLE and every measure of the pair is missing (NA), never 0. t_a / t_b: testable flag per row."""
    ap = ap.copy()
    bad = ~(t_a & t_b)
    if bad.any():
        first = list(ap.columns).index("n_shared")
        measures = [c for c in ap.columns[first:] if c not in ("catalogue_pair", "equal_catalogue_label", "state")]
        for c, m in [("n_words_gar", ~t_a), ("n_words_mac", ~t_b)] + [(c, bad) for c in measures]:
            if m.any():
                v = ap[c].astype(object).to_numpy(copy=True)
                v[m] = pd.NA
                ap[c] = v
    found = aws["all"].found
    ap["state"] = np.where(bad, "NOT_TESTABLE", np.where(found, "SHARED_WORDS_FOUND", "NOT_FOUND"))
    why = np.where(~t_a & ~t_b, "no member copy is testable in this basis on either haplotype",
                   np.where(~t_a, "no member copy of the Gar array is testable in this basis", "no member copy of the Mac array is testable in this basis"))
    ap["state_reason"] = np.where(bad, why, np.where(found, "", "no shared word found between the two arrays"))
    for c, v in restricted_pair_columns(aws, np.arange(len(ap)), ARRAY_FLAGS).items():
        ap[c] = v
    ap["array_membership_basis"] = ARRAY_MEMBERSHIP
    return ap


def finish_arrays(at, aws, arr_a, arr_b):
    """Restricted best columns and the membership column of the array table (Gar arrays first, then Mac arrays)."""
    no_test = "no member copy is testable in this basis"
    extra = restricted_unit_columns(aws, arr_a, arr_b, np.where(aws["all"].ta, "", no_test), np.where(aws["all"].tb, "", no_test), "array")
    at = pd.concat([at.reset_index(drop=True), extra.rename(columns={"best_partner_nonrepeat": "best_array_nonrepeat"})], axis=1)
    at["array_membership_basis"] = ARRAY_MEMBERSHIP
    return at


# ------------------------------------------------------------------------------------------------ controls
def carried_labels(membership, label_of):
    """{array: set of the catalogue labels of every array that any of its member copies belongs to}."""
    m = membership[["cluster_id", "copy_id"]].drop_duplicates()
    by_copy, out = {}, {}
    for a, c in zip(m["cluster_id"], m["copy_id"]):
        if label_of.get(a, ""):
            by_copy.setdefault(c, set()).add(label_of[a])
    for a, c in zip(m["cluster_id"], m["copy_id"]):
        out.setdefault(a, set()).update(by_copy.get(c, ()))
    return out


def neg1_pair_classes(arr_a, arr_b, label_of, carried):
    """Boolean matrices (Gar arrays x Mac arrays): same = equal family label; clean = different labels and no member copy of
    either array carries a family label of the other; mixed = different labels, but a label is carried on both sides; held =
    one array is a held-out case or holds a copy with a held-out label (in none of the other three)."""
    prefixes = tuple(p for v in HELDOUT_PREFIXES.values() for p in v)
    held_labels = {l for a, l in label_of.items() if l and a.startswith(prefixes)}
    lab, car, held = [], [], []
    for arr in (arr_a, arr_b):
        lab.append(np.array([label_of.get(x, "") for x in arr], object))
        car.append([set(carried.get(x, ())) | ({l} if l else set()) for x, l in zip(arr, lab[-1])])
        held.append(np.array([x.startswith(prefixes) or bool(c & held_labels) for x, c in zip(arr, car[-1])], bool))
    pos = {l: i for i, l in enumerate(sorted(set().union(*car[0], *car[1])))}
    inc = []
    for c in car:
        M = np.zeros((len(c), len(pos)), np.int64)
        for i, x in enumerate(c):
            M[i, [pos[l] for l in x]] = 1
        inc.append(M)
    common = (inc[0] @ inc[1].T) > 0
    h = held[0][:, None] | held[1][None, :]
    known = (lab[0] != "")[:, None] & (lab[1] != "")[None, :] & ~h
    equal = lab[0][:, None] == lab[1][None, :]
    return dict(same=known & equal, clean=known & ~equal & ~common, mixed=known & ~equal & common, held=h)


def control_table(k, basis, cws, aws, loc_of, side, loc, testable, reason, anchor_pairs, arr_a, arr_b, Cat, n_cat_given, n_cat_missing,
                  label_of, membership, eq_n, eq_rbh, n_pair_rows):
    """POS+, NEG-1 and ID_FLAG rows of one (k, basis); a full run and a derived run use this same function."""
    controls = []
    qf = lambda x, p: float(np.quantile(x, p)) if x.size else float("nan")
    # POS+: anchor pairs as reciprocal best copies, on each word set
    if anchor_pairs is not None:
        nb = int(cws["all"].tb.size)
        want = sorted({int(loc[loc_of[r.copy_gar]]) * nb + int(loc[loc_of[r.copy_mac]]) for r in anchor_pairs.itertuples(index=False)
                       if r.copy_gar in loc_of and r.copy_mac in loc_of and side[loc_of[r.copy_gar]] == 0 and side[loc_of[r.copy_mac]] == 1})
        keys = cws["all"].pi * nb + cws["all"].pj
        row_of = {int(keys[r]): int(r) for r in np.flatnonzero(np.isin(keys, np.array(want, np.int64)))}
        for scope, sub in anchor_pairs.groupby("scope"):
            for name in WORD_SETS:
                w = cws[name]
                n_test, n_rbh = 0, 0
                detail = []
                for r in sub.itertuples(index=False):
                    if r.copy_gar not in loc_of or r.copy_mac not in loc_of:
                        detail.append(f"{r.pair_id}: copy not in the run")
                        continue
                    ga_, gb_ = loc_of[r.copy_gar], loc_of[r.copy_mac]
                    if not (testable[ga_] and testable[gb_]):
                        detail.append(f"{r.pair_id}: NOT_TESTABLE ({reason[ga_] or reason[gb_]})")
                        continue
                    i, j = int(loc[ga_]), int(loc[gb_])
                    if not (w.ta[i] and w.tb[j]):
                        detail.append(f"{r.pair_id}: NOT_TESTABLE (no {WORD_SET_TEXT[name]} in the {'Gar' if not w.ta[i] else 'Mac'} copy)")
                        continue
                    n_test += 1
                    x = row_of.get(i * nb + j)
                    rb = x is not None and bool(w.reciprocal[x])
                    n_rbh += int(rb)
                    n_sh = 0 if x is None else int(w.shared[x])
                    if name == "all":
                        txt = (f"shared {n_sh}, jaccard {0 if x is None else w.score[x]:.4g}, "
                               f"specific {0 if x is None else int(cws['specific'].shared[x])}, ")
                    else:
                        txt = f"shared {name} words {n_sh}, "
                    detail.append(f"{r.pair_id}: {txt}reciprocal best {'yes' if rb else 'no'} (ties gar {w.n_ties_a[i]}, mac {w.n_ties_b[j]})")
                controls.append(dict(control="POS+", scope=f"anchor_{scope}" + ("" if name == "all" else f"_{name}"), k=k, basis_family=basis,
                                     question="CopyWeave accepted anchor pairs come out as reciprocal best copies "
                                              + ("(Jaccard, ties kept)" if name == "all" else f"({name} words, ties kept)"),
                                     n=n_rbh, denominator=n_test, n_given=len(sub), value=(n_rbh / n_test if n_test else np.nan),
                                     expected="all", result=("pass" if n_test and n_rbh == n_test else ("not testable" if not n_test else "fail")),
                                     detail="; ".join(detail), array_membership_basis=COPY_LEVEL_ROW))
    # NEG-1: arrays of other families (catalogue labels define the control set only, never evidence)
    a = aws["all"]
    tt = a.ta[:, None] & a.tb[None, :]
    cls = {n: m & tt for n, m in neg1_pair_classes(arr_a, arr_b, label_of, carried_labels(membership, label_of)).items()}
    shape = (len(arr_a), len(arr_b))
    JA, QA = np.zeros(shape), np.zeros(shape, np.int64)
    JA[a.pi, a.pj] = a.score
    QA[a.pi, a.pj] = a.shared
    contm = np.maximum(QA / np.maximum(a.n_a[:, None], 1), QA / np.maximum(a.n_b[None, :], 1))
    rba = {}
    for name in WORD_SETS:
        w = aws[name]
        rba[name] = np.zeros(shape, bool)
        rba[name][w.pi[w.reciprocal], w.pj[w.reciprocal]] = True
    catm = Cat & tt & ~cls["held"]
    jc, jd = JA[catm], JA[cls["clean"]]
    q99, jmax = qf(jd, 0.99), qf(jd, 1.0)
    note = "held-out arrays excluded"
    for scope, m, what in (
            ("array_pairs_other_family", cls["clean"], "sharing between arrays of different catalogue families without a member copy that carries a "
             "family label of the other array (labels define the control set only)"),
            ("array_pairs_mixed_label", cls["mixed"], "array pairs of different catalogue labels that have a family label in common through member "
             "copies: not a negative set, reported separately")):
        x, c = JA[m], contm[m]
        txt = (f"jaccard q50 {qf(x, .5):.4g}, q90 {qf(x, .9):.4g}, q95 {qf(x, .95):.4g}, q99 {qf(x, .99):.4g}, max {qf(x, 1.0):.4g}; "
               f"max containment q99 {qf(c, .99):.4g}, max {qf(c, 1.0):.4g}; reciprocal best arrays {int((rba['all'] & m).sum())} (all words), "
               f"{int((rba['nonrepeat'] & m).sum())} (nonrepeat), {int((rba['specific'] & m).sum())} (specific); {note}")
        if scope == "array_pairs_other_family":
            txt += (f"; catalogue pairs compared {int(catm.sum())} of {int(Cat.sum())} placed ({n_cat_given} given, {n_cat_missing} not in the run): "
                    f"jaccard median {qf(jc, .5):.4g}, above NEG-1 q99 {int((jc > q99).sum())}, above NEG-1 max {int((jc > jmax).sum())}, "
                    f"reciprocal best arrays {int((rba['all'] & catm).sum())}")
        controls.append(dict(control="NEG-1", scope=scope, k=k, basis_family=basis, question=what, n=int((x > 0).sum()), denominator=int(x.size),
                             n_given=np.nan, value=qf(x, .99), expected="reported (value = jaccard q99)", result="reported", detail=txt,
                             array_membership_basis=ARRAY_MEMBERSHIP))
    lim = CONTROL_RULES["neg1_max_false_link_share"]
    for name in WORD_SETS:
        bad = rba[name] & cls["clean"]
        n_bad, n_same = int(bad.sum()), int((rba[name] & cls["same"]).sum())
        den = n_bad + n_same
        share = n_bad / den if den else np.nan
        lst = "; ".join(f"{arr_a[i]}|{arr_b[j]}" for i, j in zip(*np.nonzero(bad)))
        controls.append(dict(control="NEG-1", scope="reciprocal_best_arrays_other_family" + ("" if name == "all" else f"_{name}"), k=k, basis_family=basis,
                             question=f"share of the reciprocal best array pairs ({name} words) that join two arrays without a family label in common",
                             n=n_bad, denominator=den, n_given=np.nan, value=share, expected=f"<= {lim}",
                             result=("not testable" if not den else ("pass" if share <= lim else "fail")),
                             detail=f"same label {n_same}, no label in common {n_bad}, mixed-label pairs left out {int((rba[name] & cls['mixed']).sum())}; {note}"
                                    + (f"; pairs: {lst}" if lst else ""), array_membership_basis=ARRAY_MEMBERSHIP))
    controls.append(dict(control="ID_FLAG", scope="copy_pairs_equal_native_id", k=k, basis_family=basis,
                         question="copy pairs with the same native id on both haplotypes (flagged, never used); denominator = written pair rows",
                         n=eq_n, denominator=n_pair_rows, value=np.nan, expected="reported", result="reported", n_given=np.nan,
                         detail=f"of these, reciprocal best {eq_rbh}", array_membership_basis=COPY_LEVEL_ROW))
    return pd.DataFrame(controls)


# ------------------------------------------------------------------------------------------------ provenance / writing
def code_state():
    """Commit of the code that runs and the state of its git tree: 'clean', 'dirty' (any changed or untracked file) or
    'unknown' (not a git tree)."""
    here = os.path.dirname(os.path.abspath(__file__))
    git = lambda *a: subprocess.run(["git", "--no-optional-locks", "-c", "safe.directory=*", "-C", here, *a], capture_output=True, text=True, timeout=120)
    try:
        c, s = git("rev-parse", "HEAD"), git("status", "--porcelain")
    except (OSError, subprocess.SubprocessError):
        return dict(commit="unknown", tree="unknown", n_changed_files=None)
    if c.returncode or s.returncode:
        return dict(commit="unknown", tree="unknown", n_changed_files=None)
    n = len([x for x in s.stdout.splitlines() if x.strip()])
    return dict(commit=c.stdout.strip(), tree="dirty" if n else "clean", n_changed_files=n)


def require_clean_tree(allow_dirty=False):
    """The code record for the headers. A run from a tree that is not clean is refused unless allow_dirty is given; the
    flag is part of the record."""
    st = code_state()
    if st["tree"] != "clean" and not allow_dirty:
        raise RuntimeError(f"the code tree is {st['tree']} (commit {st['commit']}): commit first, or give --allow-dirty (written into every header)")
    return dict(st, allow_dirty_flag=bool(allow_dirty))


def md5_file(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def header_lines(prov, maturity, reason, extra=()):
    lines = ["#weave-provenance: " + json.dumps(prov, sort_keys=True), "# coordinates: 0-based half-open", f"# maturity: {maturity} {reason}",
             "# units: " + UNITS_NOTE]
    lines += ["# " + e for e in extra]
    return "\n".join(lines) + "\n"


def write_table(df, path, header):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "wt", encoding="utf-8", newline="\n") as fh:
        fh.write(header)
        df.to_csv(fh, sep="\t", index=False, lineterminator="\n", na_rep="NA")


# ------------------------------------------------------------------------------------------------ one (k, basis) run
def run_basis(copies, seqs, labels, reasons, arrays, k, background_source=None, hap_prefix=None, settings=SETTINGS, log=print,
              minimal=False, bg_cache=None, bg_cache_key=None, spill_dir=None):
    """Accumulate every count of one basis at one k. background_source: FastaSource / DictSource of the whole assembly
    (both haplotypes; contigs assigned to a haplotype by hap_prefix) or None (panel background). bg_cache: folder where the
    background counts of a shard group are stored and reused (a later basis whose words are a subset of the stored words
    reuses them; a word that is not stored stops the run). Returns (engine, background name, contigs not assigned)."""
    S = settings
    eng = CrossHap(copies, seqs, labels, reasons, arrays, k, n_shards=S["n_shards"], minimal=minimal)
    if spill_dir:
        eng.spill(spill_dir)
    else:
        eng.count_windows()
    bg_name = "genome" if background_source is not None else "panel"
    eng.background_name = bg_name
    groups = np.array_split(np.arange(S["n_shards"]), S["n_scan_groups"]) if background_source is not None else [np.arange(S["n_shards"])]
    t0 = time.time()
    skipped = []
    for g in groups:
        unions, bgc = {}, None
        if background_source is not None:
            cache = None
            if bg_cache:
                os.makedirs(bg_cache, exist_ok=True)
                cache = os.path.join(bg_cache, f"bg_k{k}_shards{'-'.join(map(str, map(int, g)))}.npz")
                meta = os.path.join(bg_cache, f"bg_k{k}_shards{'-'.join(map(str, map(int, g)))}.json")
            if cache and os.path.exists(cache) and os.path.exists(meta) and json.load(open(meta)).get("key") == bg_cache_key:
                z = np.load(cache)
                unions = {int(s): z[f"u{int(s)}"] for s in g}
                bgc = {h: {int(s): z[f"c{h}{int(s)}"] for s in g} for h in hap_prefix}
                skipped = json.load(open(meta)).get("skipped", [])
                log(f"  k={k} background of shards {list(map(int, g))} read from the cache ({sum(u.size for u in unions.values())} words)")
            else:
                unions = {int(s): eng.shard_union(int(s)) for s in g}
                tb = time.time()
                bgc, skipped = background_counts(background_source, hap_prefix, unions, k, cap=S["count_cap"], bitset_bits=S["bitset_bits"],
                                                 n_shards=S["n_shards"], log=log, threads=S.get("scan_threads", 1))
                log(f"  k={k} background scan of shards {list(map(int, g))}: {sum(u.size for u in unions.values())} words, {time.time() - tb:.0f} s")
                if cache:
                    arrs = {f"u{s}": u for s, u in unions.items()}
                    arrs.update({f"c{h}{s}": bgc[h][s] for h in bgc for s in bgc[h]})
                    np.savez(cache, **arrs)
                    with open(meta, "w") as fh:
                        json.dump(dict(key=bg_cache_key, skipped=skipped), fh)
        for s in g:
            s = int(s)
            bg = {h: bgc[h][s] for h in bgc} if bgc is not None else None
            eng.process_shard(s, background=bg, union=unions.get(s), cap=S["count_cap"])
        unions, bgc = None, None
    eng.timings["total"] = time.time() - t0
    log(f"  k={k} shards done in {time.time() - t0:.0f} s")
    return eng, bg_name, skipped


# ------------------------------------------------------------------------------------------------ tables
def _membership_matrix(eng, side):
    from scipy import sparse
    arr, cp = eng.arr_members[side]
    n_arr = len(eng.arr_ids[side])
    n_cp = eng.ia.size if side == 0 else eng.ib.size
    return sparse.csr_matrix((np.ones(arr.size, np.int64), (arr, cp)), shape=(n_arr, n_cp))


def _best_matrix(best, shape):
    from scipy import sparse
    r = np.repeat(np.arange(len(best)), [b.size for b in best]) if len(best) else np.zeros(0, np.int64)
    c = np.concatenate(best) if len(best) and sum(b.size for b in best) else np.zeros(0, np.int64)
    return sparse.csr_matrix((np.ones(r.size, np.int64), (r, c)), shape=shape)


def _ids(ids, idx, max_n=None):
    idx = list(idx)
    if max_n is not None and len(idx) > max_n:
        return ";".join(ids[i] for i in idx[:max_n]) + f";... ({len(idx)} tied)"
    return ";".join(ids[i] for i in idx)


def build_tables(eng, basis, catalogue_pairs=None, cluster_label=None, anchor_pairs=None, settings=SETTINGS, pair_sink=None):
    """Turn the accumulated counts of one (k, basis) into the copy, copy-pair, array, array-pair and control tables."""
    from scipy import sparse
    S = settings
    k = eng.k
    bgs = "_bg_" + eng.background_name
    cp = eng.copies
    ids = cp["copy_id"].tolist()
    nat = cp["native_id"].astype(str).to_numpy() if "native_id" in cp else np.array([""] * len(cp), object)
    ia, ib = eng.ia, eng.ib
    ta, tb = eng.testable[ia], eng.testable[ib]
    nwa, nwb = eng.C["n_words"][ia], eng.C["n_words"][ib]
    P = eng.P
    Sall = P["all"]
    J, br, bc = best_sets(Sall, nwa, nwb, ta, tb)
    bsr, bsc = best_by_count(P["spec"], ta, tb)
    BestA = np.zeros(Sall.shape, bool)
    BestB = np.zeros(Sall.shape, bool)
    for i, b in enumerate(br):
        BestA[i, b] = True
    for j, b in enumerate(bc):
        BestB[b, j] = True
    # copies of a catalogue pair of arrays (tag only; never restricts)
    arr_a, arr_b = eng.arr_ids[0], eng.arr_ids[1]
    pos_a = {c: i for i, c in enumerate(arr_a)}
    pos_b = {c: i for i, c in enumerate(arr_b)}
    Cat = np.zeros((len(arr_a), len(arr_b)), bool)
    n_cat_given = 0
    cat_missing = []
    if catalogue_pairs is not None:
        for r in catalogue_pairs.itertuples(index=False):
            n_cat_given += 1
            if r.cluster_a in pos_a and r.cluster_b in pos_b:
                Cat[pos_a[r.cluster_a], pos_b[r.cluster_b]] = True
            else:
                cat_missing.append(f"{r.cluster_a}|{r.cluster_b}")
    MemA, MemB = _membership_matrix(eng, 0), _membership_matrix(eng, 1)
    CatCopy = (MemA.T @ sparse.csr_matrix(Cat.astype(np.int64)) @ MemB).toarray() > 0
    # ---- copy pairs (numbers kept as int32 arrays; the table is built in chunks, strings mapped as objects)
    pi, pj = np.nonzero(Sall)
    pi, pj = pi.astype(np.int32), pj.astype(np.int32)
    shared = Sall[pi, pj]
    nonrep = P["nonrep"][pi, pj]
    spec = P["spec"][pi, pj]
    nonfam = P["nonfam"][pi, pj]
    C = eng.C
    cws = word_sets(pi, pj, shared, nonrep, spec, nwa, nwb, C["n_words_in_repeat"][ia], C["n_words_in_repeat"][ib],
                    C["n_words_specific_own"][ia], C["n_words_specific_own"][ib], ta, tb)
    # bp coverage of selected pairs (best partners with <= coverage_ties_max ties, and anchor pairs)
    sel = set()
    for i, b in enumerate(br):
        if 0 < b.size <= S["coverage_ties_max"]:
            sel.update((i, int(j)) for j in b)
    for j, b in enumerate(bc):
        if 0 < b.size <= S["coverage_ties_max"]:
            sel.update((int(i), j) for i in b)
    loc_of = {c: i for i, c in enumerate(ids)}
    if anchor_pairs is not None:
        for r in anchor_pairs.itertuples(index=False):
            if r.copy_gar in loc_of and r.copy_mac in loc_of:
                i, j = int(eng.loc[loc_of[r.copy_gar]]), int(eng.loc[loc_of[r.copy_mac]])
                if eng.side[loc_of[r.copy_gar]] == 0 and eng.side[loc_of[r.copy_mac]] == 1 and Sall[i, j] > 0:
                    sel.add((i, j))
    cov = {}
    for (i, j) in sorted(sel):
        if Sall[i, j] > 0:
            cov[(i, j)] = pair_coverage(eng.seqs[ia[i]], eng.seqs[ib[j]], k)
    key = pi.astype(np.int64) * Sall.shape[1] + pj
    ca = np.full(key.size, np.nan, np.float32)
    cb = np.full(key.size, np.nan, np.float32)
    if cov:
        cov_keys = np.array([i * Sall.shape[1] + j for (i, j) in cov], np.int64)
        cov_vals = np.array(list(cov.values()), float).reshape(-1, 2)
        o = np.argsort(cov_keys)
        cov_keys, cov_vals = cov_keys[o], cov_vals[o]
        pos = np.searchsorted(cov_keys, key)
        pos[pos >= cov_keys.size] = 0
        has = cov_keys[pos] == key
        ca[has], cb[has] = cov_vals[pos[has], 0], cov_vals[pos[has], 1]
    key = None
    # output-size rule (fixed in advance)
    n_pairs_total = int(pi.size)
    size_rule = "all pairs with >= 1 shared word written"
    repeat_only = np.zeros(n_pairs_total, bool)
    if n_pairs_total > S["pair_rows_max"]:
        repeat_only = (nonrep == 0) & (spec == 0)
        size_rule = (f"{n_pairs_total} pairs > {S['pair_rows_max']}: pairs whose shared words are all in soft-masked repeat "
                     f"sequence and none specific ({int(repeat_only.sum())}) are counted per copy (n_partner_copies_repeat_only_not_written), not written")
    ids_arr = np.array(ids, object)
    lab_arr = np.array(eng.labels, object)
    cov_text = "not computed {not a best partner of either copy (<= %d ties) nor an anchor pair}" % S["coverage_ties_max"]
    yn = lambda m, yes="yes", no="no": np.array([no, yes], object)[m.astype(np.int8)]

    def pair_frame(rows):
        a_, b_ = pi[rows], pj[rows]
        ga_, gb_ = ia[a_], ib[b_]
        sh_ = shared[rows].astype(np.int64)
        sp_, nf_, nr_ = spec[rows].astype(np.int64), nonfam[rows].astype(np.int64), nonrep[rows].astype(np.int64)
        oa_, ob_ = P["occ_a"][a_, b_].astype(np.int64), P["occ_b"][a_, b_].astype(np.int64)
        f = pd.DataFrame({
            "k": k, "basis_family": basis, "copy_gar": ids_arr[ga_], "copy_mac": ids_arr[gb_], "basis_gar": lab_arr[ga_], "basis_mac": lab_arr[gb_],
            "n_words_gar": nwa[a_], "n_words_mac": nwb[b_], "n_shared": sh_, "jaccard": J[a_, b_],
            "containment_gar_in_mac": sh_ / np.maximum(nwa[a_], 1), "containment_mac_in_gar": sh_ / np.maximum(nwb[b_], 1),
            f"n_shared_specific{bgs}": sp_, "n_shared_family_panel": sh_ - nf_, f"n_shared_other{bgs}": nf_ - sp_,
            "n_shared_in_repeat": sh_ - nr_, "occ_shared_gar": oa_, "occ_shared_mac": ob_,
            "occ_share_gar": oa_ / np.maximum(eng.C["n_windows"][ga_], 1), "occ_share_mac": ob_ / np.maximum(eng.C["n_windows"][gb_], 1),
            "mac_is_best_of_gar": yn(BestA[a_, b_]), "gar_is_best_of_mac": yn(BestB[a_, b_]),
            "reciprocal_best": yn(BestA[a_, b_] & BestB[a_, b_]),
            "equal_native_id": yn(nat[ga_] == nat[gb_], "yes {not used as evidence}"),
            "in_catalogue_array_pair": yn(CatCopy[a_, b_], "yes {tag only}"),
            "coverage_gar_by_shared": ca[rows].astype(float), "coverage_mac_by_shared": cb[rows].astype(float),
            "coverage_state": yn(~np.isnan(ca[rows]), "computed", cov_text),
            **restricted_pair_columns(cws, rows, COPY_FLAGS)})
        return f

    keep_rows = np.flatnonzero(~repeat_only)
    if pair_sink is not None:
        pair_sink.size_rule = size_rule
    eq_n, eq_rbh = 0, 0
    collected = []
    for c0 in range(0, keep_rows.size, 400_000):
        f = pair_frame(keep_rows[c0:c0 + 400_000])
        e = f["equal_native_id"].str.startswith("yes")
        eq_n += int(e.sum())
        eq_rbh += int((e & (f["reciprocal_best"] == "yes")).sum())
        if pair_sink is not None:
            pair_sink(f)
        else:
            collected.append(f)
    if pair_sink is None:
        pairs = pd.concat(collected, ignore_index=True) if collected else pair_frame(np.zeros(0, np.int64))
    else:
        pairs = None
    collected = None
    # ---- per copy
    n_partner = np.zeros(len(cp), np.int64)
    n_partner_nonrep = np.zeros(len(cp), np.int64)
    n_partner_spec = np.zeros(len(cp), np.int64)
    n_partner_rep_only = np.zeros(len(cp), np.int64)
    for arr_idx, glob in ((pi, ia), (pj, ib)):
        np.add.at(n_partner, glob[arr_idx], 1)
        np.add.at(n_partner_nonrep, glob[arr_idx], (nonrep > 0).astype(np.int64))
        np.add.at(n_partner_spec, glob[arr_idx], (spec > 0).astype(np.int64))
        np.add.at(n_partner_rep_only, glob[arr_idx], repeat_only.astype(np.int64))
    rows = []
    for side, glob, best, bests, Jm, Sp in ((0, ia, br, bsr, J, P["spec"]), (1, ib, bc, bsc, J.T, P["spec"].T)):
        other = ib if side == 0 else ia
        back = bc if side == 0 else br
        for li, gidx in enumerate(glob):
            cs = eng.seqs[gidx]
            r = cp.iloc[gidx]
            row = dict(copy_id=r.copy_id, haplotype=r.haplotype, native_id=r.get("native_id", ""), contig=r.contig, start0=int(r.start0),
                       end=int(r.end), strand=r.get("strand", ""), role=r.get("role", ""), clusters=r.get("clusters", ""), k=k,
                       basis_family=basis, basis=eng.labels[gidx], seq_bp=(cs.n_bp if cs is not None else pd.NA),
                       n_valid_bases=(cs.n_valid if cs is not None else pd.NA), n_softmasked_bases=(cs.n_lower if cs is not None else pd.NA))
            if not eng.testable[gidx]:
                row.update(state="NOT_TESTABLE", state_reason=eng.reason[gidx])
                rows.append(row)
                continue
            b = best[li]
            bs = bests[li]
            row.update({
                "n_windows": eng.C["n_windows"][gidx], "n_words": eng.C["n_words"][gidx], "n_words_multi": eng.C["n_words_multi"][gidx],
                "max_multiplicity": eng.C["max_multiplicity"][gidx], "n_words_in_repeat": eng.C["n_words_in_repeat"][gidx],
                f"n_words_specific_own{bgs}": eng.C["n_words_specific_own"][gidx], "n_words_family_own_panel": eng.C["n_words_family_own"][gidx],
                "n_words_in_other_haplotype_genome": (eng.C["n_words_in_other_genome"][gidx] if eng.background_name == "genome" else pd.NA),
                "n_words_in_other_haplotype_copies": eng.C["n_words_in_other_panel"][gidx],
                "coverage_by_other_haplotype_copies": eng.coverage_of_flags(gidx, 1),
                "coverage_by_other_haplotype_genome": (eng.coverage_of_flags(gidx, 2) if eng.background_name == "genome" else np.nan),
                f"n_words_specific_shared{bgs}": eng.C["n_words_specific_shared"][gidx],
                "n_words_family_shared_panel": eng.C["n_words_family_shared"][gidx],
                f"n_words_other_shared{bgs}": eng.C["n_words_other_shared"][gidx],
                "n_partner_copies": n_partner[gidx], "n_partner_copies_nonrepeat": n_partner_nonrep[gidx],
                "n_partner_copies_specific": n_partner_spec[gidx], "n_partner_copies_repeat_only_not_written": n_partner_rep_only[gidx],
                "best_partner_jaccard": _ids(ids, other[b], 20) if b.size else "none {no shared word}",
                "best_jaccard": float(Jm[li, b[0]]) if b.size else pd.NA, "n_best_ties": int(b.size),
                "best_is_reciprocal": ("yes" if b.size and any(li in back[j] for j in b) else "no"),
                "best_partner_specific": _ids(ids, other[bs], 20) if bs.size else "none {no specific shared word}",
                "best_specific_count": int(Sp[li, bs[0]]) if bs.size else 0,
            })
            row["state"] = "SHARED_WORDS_FOUND" if n_partner[gidx] > 0 else "NOT_FOUND"
            row["state_reason"] = "" if n_partner[gidx] > 0 else "no shared word with any copy of the other haplotype in this run (not found)"
            rows.append(row)
    copy_tab = pd.concat([pd.DataFrame(rows), restricted_unit_columns(cws, [ids[g] for g in ia], [ids[g] for g in ib], [eng.reason[g] for g in ia],
                                                                      [eng.reason[g] for g in ib], "copy")], axis=1)
    # ---- arrays
    Q = eng.Q
    nAw, nBw = eng.A[0]["n_words"], eng.A[1]["n_words"]
    n_test_a = np.asarray(MemA @ eng.testable[ia].astype(np.int64)).ravel()
    n_test_b = np.asarray(MemB @ eng.testable[ib].astype(np.int64)).ravel()
    tA, tB = n_test_a > 0, n_test_b > 0
    JA, abr, abc = best_sets(Q["all"], nAw, nBw, tA, tB)
    absr, absc = best_by_count(Q["spec"], tA, tB)
    # counterpart counts: testable copies of array X whose best partner (ties) / any specific-word partner lies in array Y
    BA = _best_matrix(br, Sall.shape)
    BB = _best_matrix(bc, Sall.T.shape)
    SP = sparse.csr_matrix((P["spec"] > 0).astype(np.int64))
    TA = sparse.diags(eng.testable[ia].astype(np.int64))
    TB = sparse.diags(eng.testable[ib].astype(np.int64))
    cnt_best_a = (MemA @ TA @ ((BA @ MemB.T) > 0).astype(np.int64)).toarray()
    cnt_best_b = (MemB @ TB @ ((BB @ MemA.T) > 0).astype(np.int64)).toarray().T
    cnt_spec_a = (MemA @ TA @ ((SP @ MemB.T) > 0).astype(np.int64)).toarray()
    cnt_spec_b = (MemB @ TB @ ((SP.T @ MemA.T) > 0).astype(np.int64)).toarray().T
    n_mem_a = np.asarray(MemA.sum(axis=1)).ravel()
    n_mem_b = np.asarray(MemB.sum(axis=1)).ravel()
    lab = cluster_label or {}
    ABest = np.zeros(Q["all"].shape, bool)
    BBest = np.zeros(Q["all"].shape, bool)
    for i, b in enumerate(abr):
        ABest[i, b] = True
    for j, b in enumerate(abc):
        BBest[b, j] = True
    ai, aj = np.nonzero((Q["all"] > 0) | Cat)
    qa = Q["all"][ai, aj]
    qspec, qother, qnonrep = Q["spec"][ai, aj], Q["other"][ai, aj], Q["nonrep"][ai, aj]
    da, db = np.maximum(n_test_a[ai], 1), np.maximum(n_test_b[aj], 1)
    apairs = pd.DataFrame(dict(
        k=k, basis_family=basis, array_gar=[arr_a[x] for x in ai], array_mac=[arr_b[x] for x in aj],
        n_member_copies_gar=n_mem_a[ai], n_member_copies_mac=n_mem_b[aj], n_testable_copies_gar=n_test_a[ai], n_testable_copies_mac=n_test_b[aj],
        n_words_gar=nAw[ai], n_words_mac=nBw[aj], n_shared=qa, jaccard=JA[ai, aj],
        containment_gar_in_mac=np.where(nAw[ai] > 0, qa / np.maximum(nAw[ai], 1), np.nan),
        containment_mac_in_gar=np.where(nBw[aj] > 0, qa / np.maximum(nBw[aj], 1), np.nan),
        **{f"n_shared_specific{bgs}": qspec, "n_shared_family_panel": qa - qspec - qother, f"n_shared_other{bgs}": qother},
        n_shared_in_repeat=qa - qnonrep,
        n_gar_copies_with_best_partner_in_mac_array=cnt_best_a[ai, aj], share_gar_copies_with_best_partner_in_mac_array=cnt_best_a[ai, aj] / da,
        n_mac_copies_with_best_partner_in_gar_array=cnt_best_b[ai, aj], share_mac_copies_with_best_partner_in_gar_array=cnt_best_b[ai, aj] / db,
        n_gar_copies_with_specific_word_in_mac_array=cnt_spec_a[ai, aj], share_gar_copies_with_specific_word_in_mac_array=cnt_spec_a[ai, aj] / da,
        n_mac_copies_with_specific_word_in_gar_array=cnt_spec_b[ai, aj], share_mac_copies_with_specific_word_in_gar_array=cnt_spec_b[ai, aj] / db,
    ))
    apairs["mac_is_best_array_of_gar"] = np.where(ABest[ai, aj], "yes", "no")
    apairs["gar_is_best_array_of_mac"] = np.where(BBest[ai, aj], "yes", "no")
    apairs["reciprocal_best_array"] = np.where(ABest[ai, aj] & BBest[ai, aj], "yes", "no")
    apairs["catalogue_pair"] = np.where(Cat[ai, aj], "yes {tag only}", "no")
    la = np.array([lab.get(x, "") for x in arr_a], object)
    lb = np.array([lab.get(x, "") for x in arr_b], object)
    apairs["equal_catalogue_label"] = np.where((la[ai] == lb[aj]) & (la[ai] != ""), "yes {label, not used as evidence}", "no")
    aws = word_sets(ai, aj, qa, qnonrep, qspec, nAw, nBw, eng.A[0]["n_words_in_repeat"], eng.A[1]["n_words_in_repeat"],
                    MemA @ C["n_words_specific_own"][ia], MemB @ C["n_words_specific_own"][ib], tA, tB)
    apairs = finish_array_pairs(apairs, tA[ai], tB[aj], aws)
    arows = []
    for side, aids, nW_, best, bests, cnt_mem, cnt_test, Jm in ((0, arr_a, nAw, abr, absr, n_mem_a, n_test_a, JA), (1, arr_b, nBw, abc, absc, n_mem_b, n_test_b, JA.T)):
        other = arr_b if side == 0 else arr_a
        back = abc if side == 0 else abr
        Aacc = eng.A[side]
        tst = tA if side == 0 else tB
        for li, aid in enumerate(aids):
            row = dict(cluster_id=aid, haplotype=eng.hap_a if side == 0 else eng.hap_b, catalogue_label=lab.get(aid, ""), k=k, basis_family=basis,
                       n_member_copies=int(cnt_mem[li]), n_testable_copies=int(cnt_test[li]))
            if not tst[li]:
                row.update(state="NOT_TESTABLE", state_reason="no member copy is testable in this basis")
                arows.append(row)
                continue
            b, bs = best[li], bests[li]
            row.update({"n_words": int(nW_[li]), "n_words_in_repeat": int(Aacc["n_words_in_repeat"][li]),
                        "n_words_in_other_haplotype_copies": int(Aacc["n_words_in_other_panel"][li]),
                        f"n_words_specific_shared{bgs}": int(Aacc["n_words_specific_shared"][li]),
                        "n_words_family_shared_panel": int(Aacc["n_words_family_shared"][li]),
                        f"n_words_other_shared{bgs}": int(Aacc["n_words_other_shared"][li]),
                        "n_partner_arrays": int(((Q["all"][li] if side == 0 else Q["all"][:, li]) > 0).sum()),
                        "best_array_jaccard": _ids(other, b) if b.size else "none {no shared word}",
                        "best_jaccard": float(Jm[li, b[0]]) if b.size else pd.NA, "n_best_ties": int(b.size),
                        "best_is_reciprocal": ("yes" if b.size and any(li in back[j] for j in b) else "no"),
                        "best_array_specific": _ids(other, bs) if bs.size else "none {no specific shared word}",
                        "state": "SHARED_WORDS_FOUND" if b.size else "NOT_FOUND",
                        "state_reason": "" if b.size else "no shared word with any array of the other haplotype in this run (not found)"})
            arows.append(row)
    array_tab = finish_arrays(pd.DataFrame(arows), aws, arr_a, arr_b)
    # ---- controls
    controls = control_table(k, basis, cws, aws, loc_of, eng.side, eng.loc, eng.testable, eng.reason, anchor_pairs, arr_a, arr_b, Cat, n_cat_given,
                             len(cat_missing), lab, eng.membership, eq_n, eq_rbh, int(keep_rows.size))
    summary = dict(k=k, basis=basis, n_pairs_with_shared_word=int(n_pairs_total), size_rule=size_rule,
                   n_pairs_written=int((~repeat_only).sum()), catalogue_pairs_not_in_run=cat_missing, n_coverage_pairs=len(cov),
                   n_copies=len(cp), n_testable=int(eng.testable.sum()), timings={str(a): round(b, 1) for a, b in eng.timings.items()})
    return dict(copies=copy_tab, pairs=pairs, arrays=array_tab, array_pairs=apairs,
                controls=controls, summary=summary)


def neg2_summary(eng):
    """NEG-2 chance sharing after the dinucleotide-preserving shuffle: per-pair distribution and best Jaccard per copy."""
    ia, ib = eng.ia, eng.ib
    S = eng.P["all"]
    nwa, nwb = eng.C["n_words"][ia], eng.C["n_words"][ib]
    J, _br, _bc = best_sets(S, nwa, nwb, eng.testable[ia], eng.testable[ib])
    return pair_distribution(S, J, eng.testable[ia], eng.testable[ib])


def pair_distribution(S, J, ta, tb):
    m = S > 0
    v = S[m].astype(np.int64)
    jv = J[m]
    bestj = np.r_[np.fmax.reduce(J, axis=1)[ta], np.fmax.reduce(J, axis=0)[tb]] if J.size else np.zeros(0)
    qf = lambda x, p: float(np.quantile(x, p)) if x.size else float("nan")
    return dict(n_pairs_with_shared_word=int(v.size), n_pairs_testable=int(ta.sum() * tb.sum()),
                shared_words_total=int(v.sum()), shared_q50=qf(v, .5), shared_q99=qf(v, .99), shared_max=int(v.max()) if v.size else 0,
                jaccard_q99=qf(jv, .99), jaccard_max=float(jv.max()) if jv.size else 0.0,
                best_jaccard_per_copy_q50=qf(bestj, .5), best_jaccard_per_copy_q99=qf(bestj, .99), best_jaccard_per_copy_max=qf(bestj, 1.0),
                n_copies_with_shared_word=int(m.any(axis=1)[ta].sum() + m.any(axis=0)[tb].sum()))


def shuffled_seqs(seqs, seed):
    """Copies of the CopySeq objects with codes shuffled per run of bases (dinucleotide counts kept); lower case cleared."""
    rng = np.random.default_rng(seed)
    out = []
    for cs in seqs:
        if cs is None:
            out.append(None)
            continue
        n = object.__new__(CopySeq)
        n.codes = dinucleotide_shuffle(cs.codes, rng)
        n.lower = np.zeros(cs.lower.size, bool)
        n.seg_off, n.seg_gstart, n.n_bp, n.n_valid, n.n_lower = cs.seg_off, cs.seg_gstart, cs.n_bp, cs.n_valid, 0
        out.append(n)
    return out


# ------------------------------------------------------------------------------------------------ driver
CASE_PREFIXES = {"TRIM": ("TRIM-",), "CTL": ("CTL-",), "GFC139": ("GFC139-",)}
HELDOUT_PREFIXES = {"NLR": ("GFC012-", "NLR-")}


def read_inputs(inputs_dir):
    rd = lambda n: pd.read_csv(os.path.join(inputs_dir, n), sep="\t", dtype=str, keep_default_na=False)
    copies = rd("copies.tsv")
    copies["start0"] = copies["start0"].astype(int)
    copies["end"] = copies["end"].astype(int)
    segs = rd("cds_segments.tsv")
    segs["start0"] = segs["start0"].astype(int)
    segs["end"] = segs["end"].astype(int)
    clusters = rd("clusters.tsv")
    cat = rd("catalogue_pairs.tsv")
    labels = dict(zip(*[rd("cluster_labels.tsv")[c] for c in ("cluster_id", "catalogue_label")]))
    anchors = rd("anchor_pairs.tsv")
    inv = rd("INPUTS_md5.tsv")
    return copies, segs, clusters, cat, labels, anchors, inv


def _prov(inv, extra, code, settings=SETTINGS):
    p = dict(tool=TOOL, contract="weave-contract 0.1.0", assembly="fClaHyb", assembly_version="v1.0.2", frame="GCA_048129225.1|GCA_048129245.1",
             haplotypes={"Gar": "C_gar_", "Mac": "C_mac_"}, coordinates="0-based half-open", created=time.strftime("%Y-%m-%dT%H:%M:%S"),
             settings={k: (list(v) if isinstance(v, tuple) else v) for k, v in settings.items()}, control_rules=CONTROL_RULES, code=code,
             inputs=[dict(role=r.role, path=r.path, bytes=int(r.bytes), md5=r.md5) for r in inv.itertuples()])
    p.update(extra)
    return p


HEADER_EXTRA = [
    "cluster membership: label-seeded [METHOD NOT YET CORRECT] (HOGweave catalogue clusters and family units); "
    "catalogue pairs are a tag column and never restrict discovery",
    "background: genome = all contigs of the haplotype (Gar C_gar_*, Mac C_mac_*) of fClaHyb v1.0.2 GarMac (LG15 duplicate "
    "intervals set to N); columns _bg_genome; family words are counted against the copies of this run (_panel)",
    "repeat: soft-masked (lower-case) bases of the reference; nothing masked",
    "best partners: all words (no suffix, largest Jaccard), _nonrepeat (largest Jaccard of the words without a soft-masked "
    "occurrence in the unit), _specific (largest number of shared specific words); ties kept; NA = not testable or not measured, never 0",
    "the same native id on both haplotypes is flagged (equal_native_id) and never used"]


def _write_tag_tables(t, out_dir, tag, hc, ha):
    """Copy, array, array-pair, control, case and held-out tables of one (k, basis)."""
    write_table(t["copies"], os.path.join(out_dir, f"CROSSHAP_copies_{tag}.tsv.gz"), hc)
    write_table(t["arrays"], os.path.join(out_dir, f"CROSSHAP_arrays_{tag}.tsv.gz"), ha)
    write_table(t["array_pairs"], os.path.join(out_dir, f"CROSSHAP_array_pairs_{tag}.tsv.gz"), ha)
    write_table(t["controls"], os.path.join(out_dir, f"CROSSHAP_controls_{tag}.tsv"), ha)
    held = os.path.join(out_dir, "heldout_NLR")
    os.makedirs(held, exist_ok=True)
    for kind, folder, table in (("CASE", out_dir, CASE_PREFIXES), ("HELDOUT", held, HELDOUT_PREFIXES)):
        for name, pref in table.items():
            arr, ap = _case_rows(t["arrays"], t["array_pairs"], pref)
            write_table(arr, os.path.join(folder, f"{kind}_{name}_arrays_{tag}.tsv"), ha)
            write_table(ap, os.path.join(folder, f"{kind}_{name}_array_pairs_{tag}.tsv"), ha)


def _check_done(d, code, tag):
    """A part finished earlier is reused only when the same code commit wrote it."""
    was = (d.get("code") or {}).get("commit") if isinstance(d, dict) else None
    if was != code["commit"]:
        raise RuntimeError(f"{tag}: finished earlier by code commit {was}, this run is {code['commit']}: use a new output folder")


def _case_rows(t_arr, t_ap, prefixes, top_n=5):
    """Array rows and array-pair rows of the case arrays: catalogue pairs, best partners (on all,
    non-repeat or specific words) and the top_n pairs by Jaccard."""
    isc = lambda s: s.astype(str).str.startswith(prefixes)
    arr = t_arr[isc(t_arr["cluster_id"])]
    ap = t_ap[isc(t_ap["array_gar"]) | isc(t_ap["array_mac"])].copy()
    keep = (ap["catalogue_pair"] != "no") | (ap["mac_is_best_array_of_gar"] == "yes") | (ap["gar_is_best_array_of_mac"] == "yes")
    for c in (f"{f}_{w}" for f in ARRAY_FLAGS[:2] for w in ("nonrepeat", "specific")):
        keep |= ap[c] == "yes"
    jf = ap["jaccard"].map(lambda x: np.nan if pd.isna(x) or x in ("", "NA") else float(x)).astype(float)
    ap["rank_jaccard_gar"] = jf.groupby(ap["array_gar"]).rank(ascending=False, method="min")
    ap["rank_jaccard_mac"] = jf.groupby(ap["array_mac"]).rank(ascending=False, method="min")
    keep |= (isc(ap["array_gar"]) & (ap["rank_jaccard_gar"] <= top_n)) | (isc(ap["array_mac"]) & (ap["rank_jaccard_mac"] <= top_n))
    return arr, ap[keep]


def run_all(inputs_dir, reference, out_dir, ks=SETTINGS["ks"], bases=SETTINGS["bases"], settings=SETTINGS, contigs=None, log=print, neg2=True,
            bg_cache=None, allow_dirty=False):
    """The whole table: for every k and basis, copy / copy-pair / array / array-pair tables, then NEG-2, controls, k
    sensitivity, cases. Progressive: a (k, basis) whose DONE marker exists is not recomputed. contigs: a slice (copies and
    background restricted to these contigs; for timing only)."""
    code = require_clean_tree(allow_dirty)
    os.makedirs(out_dir, exist_ok=True)
    copies, segs, clusters, cat, labels, anchors, inv = read_inputs(inputs_dir)
    src = FastaSource(reference)
    hap_prefix = {"Gar": "C_gar_", "Mac": "C_mac_"}
    if contigs:
        copies = copies[copies["contig"].isin(contigs)].reset_index(drop=True)
        full = src

        class _Slice:
            def contigs(self_):
                return {c: L for c, L in full.contigs().items() if c in contigs}

            def fetch(self_, c, s, e):
                return full.fetch(c, s, e)
        bg_src = _Slice()
    else:
        bg_src = src
    t0 = time.time()
    seqd = load_sequences(copies, segs, src, bases=bases)
    log(f"sequences loaded: {len(copies)} copies, {time.time() - t0:.0f} s")
    slice_note = f"SLICE for timing: contigs {','.join(contigs)}" if contigs else "whole run"
    base_extra = HEADER_EXTRA + [slice_note]
    summaries = []
    controls = []
    order = sorted(bases, key=lambda b: 0 if b == "gene_span" else 1)      # the cds words are a subset: they reuse the gene_span scan
    for k in ks:
        for basis in order:
            tag = f"{basis}_k{k}"
            done = os.path.join(out_dir, f"DONE_{tag}.json")
            if os.path.exists(done):
                with open(done) as fh:
                    summaries.append(json.load(fh))
                _check_done(summaries[-1], code, tag)
                controls.append(pd.read_csv(os.path.join(out_dir, f"CROSSHAP_controls_{tag}.tsv"), sep="\t", comment="#"))
                log(f"{tag}: done earlier, kept")
                continue
            log(f"{tag}: start")
            seqs, labs, reasons = seqd[basis]
            ckey = "|".join([inv.set_index("role").loc["reference", "md5"], hashlib.md5(open(os.path.join(inputs_dir, "copies.tsv"), "rb").read()).hexdigest(),
                             ",".join(contigs or []), str(settings["n_shards"]), str(settings["n_scan_groups"]), str(settings["count_cap"])])
            eng, bg_name, skipped = run_basis(copies, seqs, labs, reasons, clusters, k, background_source=bg_src, hap_prefix=hap_prefix,
                                              settings=settings, log=log, bg_cache=bg_cache, bg_cache_key=ckey,
                                              spill_dir=os.path.join(bg_cache, "spill") if bg_cache else None)
            tb = time.time()
            prov = _prov(inv, dict(command=f"crosshap k={k} basis={basis}", k=k, basis=basis), code, settings)
            sink = PairSink(os.path.join(out_dir, f"CROSSHAP_copy_pairs_{tag}.tsv.gz"),
                            lambda rule: header_lines(prov, MATURITY_COPY, REASON_COPY, base_extra + [f"size rule: {rule}"]))
            t = build_tables(eng, basis, catalogue_pairs=cat, cluster_label=labels, anchor_pairs=anchors, settings=settings, pair_sink=sink)
            sink.close()
            t["summary"]["contigs_not_in_a_haplotype"] = skipped
            t["summary"]["seconds_tables"] = round(time.time() - tb, 1)
            hc = header_lines(prov, MATURITY_COPY, REASON_COPY, base_extra + [f"size rule: {t['summary']['size_rule']}"])
            ha = header_lines(prov, MATURITY_ARRAY, REASON_ARRAY, base_extra)
            _write_tag_tables(t, out_dir, tag, hc, ha)
            # real-pair distribution for NEG-2 comparison
            ia, ib = eng.ia, eng.ib
            J, _br, _bc = best_sets(eng.P["all"], eng.C["n_words"][ia], eng.C["n_words"][ib], eng.testable[ia], eng.testable[ib])
            t["summary"]["real_distribution"] = pair_distribution(eng.P["all"], J, eng.testable[ia], eng.testable[ib])
            t["summary"]["code"] = code
            with open(done, "w") as fh:
                json.dump(t["summary"], fh, indent=1, default=str)
            summaries.append(t["summary"])
            controls.append(t["controls"])
            log(f"{tag}: written ({t['summary']['n_pairs_with_shared_word']} copy pairs with a shared word; {time.time() - t0:.0f} s since start)")
            eng = t = J = None
    # ---- NEG-2: dinucleotide-preserving shuffle of every copy (panel background), per k and basis
    neg2_rows = []
    if neg2:
        for basis in bases:
            path = os.path.join(out_dir, f"NEG2_{basis}.json")
            if os.path.exists(path):
                with open(path) as fh:
                    d2 = json.load(fh)
                _check_done(d2, code, f"NEG2_{basis}")
                neg2_rows += d2["rows"]
                continue
            seqs, labs, reasons = seqd[basis]
            sh = shuffled_seqs(seqs, settings["shuffle_seed"])
            rows_b = []
            for k in ks:
                eng, _bg, _ = run_basis(copies, sh, labs, reasons, clusters, k, background_source=None, settings=settings, log=log, minimal=True,
                                        spill_dir=os.path.join(bg_cache, "spill") if bg_cache else None)
                d = neg2_summary(eng)
                real = next((s.get("real_distribution") for s in summaries if s["k"] == k and s["basis"] == basis), None)
                rows_b.append(dict(k=k, basis_family=basis, shuffled=d, real=real))
                eng = None
            sh = None
            with open(path, "w") as fh:
                json.dump(dict(code=code, rows=rows_b), fh, indent=1)
            neg2_rows += rows_b
    _write_final(out_dir, inv, code, settings, controls, neg2_rows, summaries, ks, bases, base_extra, dict(slice=contigs or None), t0)
    log(f"all done in {time.time() - t0:.0f} s")
    return summaries


def neg2_table(neg2_rows, seed):
    """NEG-2 rows with the decoy rule: pairs with a shared word among shuffled copies / among the real copies."""
    lim = CONTROL_RULES["neg2_max_chance_share"]
    nrows = []
    for r in neg2_rows:
        d, real = r["shuffled"], r["real"] or {}
        n_real = real.get("n_pairs_with_shared_word")
        share = d["n_pairs_with_shared_word"] / n_real if n_real else np.nan
        nrows.append(dict(control="NEG-2", scope="copy_pairs_dinucleotide_shuffled", k=r["k"], basis_family=r["basis_family"],
                          question="chance sharing per k: every copy shuffled within itself keeping dinucleotide counts (seed %d); value = copy pairs "
                                   "with a shared word, shuffled / real" % seed,
                          n=d["n_pairs_with_shared_word"], denominator=n_real if n_real else np.nan, value=share, expected=f"<= {lim}",
                          result=("not testable" if not n_real else ("pass" if share <= lim else "fail")), n_given=np.nan,
                          detail=(f"shuffled: pairs with a shared word {d['n_pairs_with_shared_word']} of {d['n_pairs_testable']}, shared words {d['shared_words_total']}, "
                                  f"per-pair shared q99 {d['shared_q99']}, max {d['shared_max']}; best Jaccard per copy q50 {d['best_jaccard_per_copy_q50']:.4g}, "
                                  f"q99 {d['best_jaccard_per_copy_q99']:.4g}, max {d['best_jaccard_per_copy_max']:.4g} | real: pairs with a shared word "
                                  f"{n_real}, best Jaccard per copy q50 {real.get('best_jaccard_per_copy_q50')}, "
                                  f"q99 {real.get('best_jaccard_per_copy_q99')}"), array_membership_basis=COPY_LEVEL_ROW))
    return pd.DataFrame(nrows)


def _write_final(out_dir, inv, code, settings, controls, neg2_rows, summaries, ks, bases, extra, more, t0, prov_extra=None):
    """Controls of all k, k sensitivity and the run summary."""
    nt = neg2_table(neg2_rows, settings["shuffle_seed"])
    allc = pd.concat(controls + [nt], ignore_index=True) if controls or len(nt) else pd.DataFrame()
    prov = _prov(inv, dict(command="crosshap controls", ks=list(ks), bases=list(bases), **(prov_extra or {})), code, settings)
    h = header_lines(prov, MATURITY_ARRAY, REASON_ARRAY, extra)
    write_table(allc, os.path.join(out_dir, "CROSSHAP_controls_all.tsv"), h)
    ksens = k_sensitivity(out_dir, ks, bases)
    if ksens is not None:
        write_table(ksens, os.path.join(out_dir, "CROSSHAP_k_sensitivity_array_pairs.tsv.gz"), h)
    with open(os.path.join(out_dir, "CROSSHAP_run_summary.json"), "w") as fh:
        json.dump(dict(provenance=prov, summaries=summaries, neg2=neg2_rows, seconds=round(time.time() - t0, 1), **more), fh, indent=1, default=str)


class PairSink:
    """Writes the copy-pair table chunk by chunk (gz TSV with the header lines; the size rule is set by build_tables)."""

    def __init__(self, path, header_fn):
        self.path, self.header_fn, self.size_rule, self.n = path, header_fn, "", 0
        self.fh = None

    def __call__(self, frame):
        if self.fh is None:
            self.fh = gzip.open(self.path, "wt", encoding="utf-8", newline="\n")
            self.fh.write(self.header_fn(self.size_rule))
            frame.to_csv(self.fh, sep="\t", index=False, lineterminator="\n", na_rep="NA")
        else:
            frame.to_csv(self.fh, sep="\t", index=False, header=False, lineterminator="\n", na_rep="NA")
        self.n += len(frame)

    def close(self):
        if self.fh is not None:
            self.fh.close()


def k_sensitivity(out_dir, ks, bases):
    """Array pairs that are catalogue pairs or reciprocal best (all words) at any k, the k values side by side, each with its
    state and reason. A pair without a row in the array-pair table of one k is NOT_FOUND there (measured, 0 shared words: every
    pair with a shared word is written) only when both arrays are testable at that k; else NOT_TESTABLE with missing values."""
    parts = []
    key = ["array_gar", "array_mac"]
    for basis in bases:
        tabs, test = {}, {}
        for k in ks:
            p = os.path.join(out_dir, f"CROSSHAP_array_pairs_{basis}_k{k}.tsv.gz")
            if not os.path.exists(p):
                continue
            t = pd.read_csv(p, sep="\t", comment="#", dtype=str, keep_default_na=False)
            a = pd.read_csv(os.path.join(out_dir, f"CROSSHAP_arrays_{basis}_k{k}.tsv.gz"), sep="\t", comment="#", dtype=str, keep_default_na=False)
            tabs[k] = t
            test[k] = dict(zip(a["cluster_id"], a["state"] != "NOT_TESTABLE"))
        sel = {}
        for k, t in tabs.items():
            m = (t["catalogue_pair"] != "no") | (t["reciprocal_best_array"] == "yes")
            sel.update({(g, h): c for g, h, c in zip(t.loc[m, "array_gar"], t.loc[m, "array_mac"], t.loc[m, "catalogue_pair"])})
        rows = {p: dict(basis_family=basis, array_gar=p[0], array_mac=p[1], catalogue_pair=sel[p]) for p in sorted(sel)}
        for k, t in tabs.items():
            cols = ["jaccard", "n_shared", [c for c in t.columns if c.startswith("n_shared_specific")][0], "reciprocal_best_array",
                    "reciprocal_best_array_nonrepeat", "reciprocal_best_array_specific", "state", "state_reason"]
            have = {r[:2]: r[2:] for r in t[key + cols].itertuples(index=False, name=None) if r[:2] in rows}
            for p, row in rows.items():
                if p in have:
                    v = have[p]
                elif test[k].get(p[0], False) and test[k].get(p[1], False):
                    v = ["0.0", "0", "0", "no", "no", "no", "NOT_FOUND", "no shared word found between the two arrays"]
                else:
                    v = [pd.NA] * 6 + ["NOT_TESTABLE", "an array of the pair has no testable member copy in this basis at this k"]
                row.update({f"{c}_k{k}": x for c, x in zip(cols, v)})
        if rows:
            parts.append(pd.DataFrame(list(rows.values())))
    if not parts:
        return None
    out = pd.concat(parts, ignore_index=True)
    out["array_membership_basis"] = ARRAY_MEMBERSHIP
    return out


# ------------------------------------------------------------------------------------------------ derived run
_SAME_SETTINGS = ("count_cap", "shuffle_seed", "coverage_ties_max")


def _read_prov(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as fh:
        line = fh.readline()
    if not line.startswith("#weave-provenance: "):
        raise RuntimeError(f"{path}: no provenance header")
    return json.loads(line.split(": ", 1)[1])


def _same_flags(tag, names, table, best):
    """Stop when the stored all-words best flags differ from the flags computed here from the stored counts."""
    for c, m in zip(names, (best.best_of_a, best.best_of_b, best.reciprocal)):
        if not ((table[c] == "yes").to_numpy() == m).all():
            raise RuntimeError(f"{tag}: stored {c} differs from the flags computed from the stored counts")


def derive_all(source_dir, out_dir, ks=SETTINGS["ks"], bases=SETTINGS["bases"], settings=SETTINGS, log=print, allow_dirty=False, source_note=""):
    """The tables of a finished run with the columns that follow from its stored counts (no genome scan, no word is counted
    again): best partners on non-repeat and specific words, states and missing values, controls, k sensitivity, cases. The
    stored measures are copied as text. The functions are those of the full run (tested: same tables). It stops when the
    stored tables do not hold every pair with a shared word, or when the all-words best flags computed here from the stored
    counts differ from the stored flags. Progressive per (k, basis)."""
    code = require_clean_tree(allow_dirty)
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    run_name = os.path.basename(os.path.normpath(source_dir))
    _copies, _segs, clusters, cat, labels, anchors, inv = read_inputs(os.path.join(source_dir, "inputs"))
    tab = lambda n: pd.read_csv(os.path.join(source_dir, n), sep="\t", comment="#", dtype=str, keep_default_na=False)
    num = lambda s: np.array([0 if x in ("", "NA") else int(float(x)) for x in s], np.int64)
    extra = HEADER_EXTRA + [f"derived from the stored counts of run {run_name}, nothing recounted: the measures of that run are copied, "
                            "the other columns are computed from them"]
    summaries, controls = [], []
    for k in ks:
        for basis in sorted(bases, key=lambda b: 0 if b == "gene_span" else 1):
            tag = f"{basis}_k{k}"
            done = os.path.join(out_dir, f"DONE_{tag}.json")
            if os.path.exists(done):
                with open(done) as fh:
                    summaries.append(json.load(fh))
                _check_done(summaries[-1], code, tag)
                controls.append(pd.read_csv(os.path.join(out_dir, f"CROSSHAP_controls_{tag}.tsv"), sep="\t", comment="#"))
                log(f"{tag}: done earlier, kept")
                continue
            names = {n: f"CROSSHAP_{n}_{tag}.tsv.gz" for n in ("copies", "copy_pairs", "arrays", "array_pairs")}
            pair_path = os.path.join(source_dir, names["copy_pairs"])
            sp = _read_prov(pair_path)
            diff = [x for x in _SAME_SETTINGS if sp["settings"].get(x) != settings[x]]
            if diff or sp["k"] != k or sp["basis"] != basis:
                raise RuntimeError(f"{tag}: the source run has other settings {diff} or another k / basis")
            src = dict(run=run_name, created=sp.get("created"), code=sp.get("code", "not recorded in the source header"), note=source_note,
                       md5={f: md5_file(os.path.join(source_dir, f)) for f in names.values()})
            prov = _prov(inv, dict(command=f"crosshap --derive-from k={k} basis={basis}", k=k, basis=basis, derived_from=src), code, settings)
            with open(os.path.join(source_dir, f"DONE_{tag}.json")) as fh:
                summary = json.load(fh)
            # ---- copies (table order: Gar copies, then Mac copies)
            ct = tab(names["copies"])
            side = np.where(ct["haplotype"] == "Gar", 0, 1)
            nA = int((side == 0).sum())
            if (side[:nA] != 0).any() or len(ct) != summary["n_copies"]:
                raise RuntimeError(f"{tag}: copy table incomplete or in another order")
            ids = ct["copy_id"].tolist()
            ids_a, ids_b = ids[:nA], ids[nA:]
            loc = np.r_[np.arange(nA), np.arange(len(ids) - nA)]
            testable = (ct["state"] != "NOT_TESTABLE").to_numpy()
            reason = ["" if t else r for r, t in zip(ct["state_reason"], testable)]
            nw, nr = num(ct["n_words"]), num(ct["n_words_in_repeat"])
            so = num(ct[[c for c in ct.columns if c.startswith("n_words_specific_own")][0]])
            # ---- copy pairs
            spec_col = [c for c in pd.read_csv(pair_path, sep="\t", comment="#", nrows=0).columns if c.startswith("n_shared_specific")][0]
            cats = ("copy_gar", "copy_mac", *COPY_FLAGS, "equal_native_id")
            p = pd.read_csv(pair_path, sep="\t", comment="#", usecols=[*cats, "n_shared", "n_shared_in_repeat", spec_col], dtype={c: "category" for c in cats})
            n_rows = len(p)
            if n_rows != summary["n_pairs_with_shared_word"]:
                raise RuntimeError(f"{tag}: {n_rows} pair rows stored, {summary['n_pairs_with_shared_word']} pairs share a word: a full run is needed")
            idx = []
            for c, own in (("copy_gar", ids_a), ("copy_mac", ids_b)):
                pos = {x: i for i, x in enumerate(own)}
                idx.append(np.array([pos[x] for x in p[c].cat.categories], np.int64)[p[c].cat.codes.to_numpy()])
            sh = p["n_shared"].to_numpy(np.int64)
            cws = word_sets(idx[0], idx[1], sh, sh - p["n_shared_in_repeat"].to_numpy(np.int64), p[spec_col].to_numpy(np.int64), nw[:nA], nw[nA:],
                            nr[:nA], nr[nA:], so[:nA], so[nA:], testable[:nA], testable[nA:])
            _same_flags(tag, COPY_FLAGS, p, cws["all"])
            eq = p["equal_native_id"].astype(str).str.startswith("yes").to_numpy()
            eq_n, eq_rbh = int(eq.sum()), int((eq & cws["all"].reciprocal).sum())
            p = sh = eq = None
            hc = header_lines(prov, MATURITY_COPY, REASON_COPY, extra + [f"size rule: {summary['size_rule']}"])
            ha = header_lines(prov, MATURITY_ARRAY, REASON_ARRAY, extra)
            _append_pair_columns(pair_path, os.path.join(out_dir, names["copy_pairs"]), hc, cws, n_rows)
            ct = pd.concat([ct, restricted_unit_columns(cws, ids_a, ids_b, reason[:nA], reason[nA:], "copy")], axis=1)
            # ---- arrays (table order: Gar arrays, then Mac arrays)
            at = tab(names["arrays"])
            s_arr = np.where(at["haplotype"] == "Gar", 0, 1)
            mA = int((s_arr == 0).sum())
            if (s_arr[:mA] != 0).any():
                raise RuntimeError(f"{tag}: array table in another order")
            arr_a, arr_b = at["cluster_id"].tolist()[:mA], at["cluster_id"].tolist()[mA:]
            tarr = (at["state"] != "NOT_TESTABLE").to_numpy()
            aw, ar = num(at["n_words"]), num(at["n_words_in_repeat"])
            so_of = dict(zip(ids, so))
            own_spec = {}
            for a_, c_ in clusters[["cluster_id", "copy_id"]].itertuples(index=False, name=None):
                own_spec[a_] = own_spec.get(a_, 0) + int(so_of.get(c_, 0))
            aso = np.array([own_spec.get(x, 0) for x in (*arr_a, *arr_b)], np.int64)
            ap = tab(names["array_pairs"])
            pa, pb = {c: i for i, c in enumerate(arr_a)}, {c: i for i, c in enumerate(arr_b)}
            ai, aj = np.array([pa[x] for x in ap["array_gar"]], np.int64), np.array([pb[x] for x in ap["array_mac"]], np.int64)
            q = num(ap["n_shared"])
            aws = word_sets(ai, aj, q, q - num(ap["n_shared_in_repeat"]), num(ap[spec_col]), aw[:mA], aw[mA:], ar[:mA], ar[mA:],
                            aso[:mA], aso[mA:], tarr[:mA], tarr[mA:])
            _same_flags(tag, ARRAY_FLAGS, ap, aws["all"])
            Cat = np.zeros((mA, len(arr_b)), bool)
            missing = 0
            for r in cat.itertuples(index=False):
                if r.cluster_a in pa and r.cluster_b in pb:
                    Cat[pa[r.cluster_a], pb[r.cluster_b]] = True
                else:
                    missing += 1
            ctl = control_table(k, basis, cws, aws, {c: i for i, c in enumerate(ids)}, side, loc, testable, reason, anchors, arr_a, arr_b, Cat,
                                len(cat), missing, labels, clusters, eq_n, eq_rbh, n_rows)
            t = dict(copies=ct, arrays=finish_arrays(at, aws, arr_a, arr_b), array_pairs=finish_array_pairs(ap, tarr[:mA][ai], tarr[mA:][aj], aws),
                     controls=ctl)
            _write_tag_tables(t, out_dir, tag, hc, ha)
            summary.update(code=code, derived_from=src)
            with open(done, "w") as fh:
                json.dump(summary, fh, indent=1, default=str)
            summaries.append(summary)
            controls.append(ctl)
            log(f"{tag}: written ({n_rows} copy pairs; {time.time() - t0:.0f} s since start)")
            cws = aws = t = ct = at = ap = None
    neg2_rows, nsrc = [], {}
    for basis in bases:
        path = os.path.join(source_dir, f"NEG2_{basis}.json")
        if not os.path.exists(path):
            log(f"NEG2_{basis}.json not in the source run: no NEG-2 row for this basis")
            continue
        with open(path) as fh:
            d = json.load(fh)
        rows = [r for r in (d["rows"] if isinstance(d, dict) else d) if r["k"] in ks]
        nsrc[f"NEG2_{basis}.json"] = md5_file(path)
        with open(os.path.join(out_dir, f"NEG2_{basis}.json"), "w") as fh:
            json.dump(dict(code=code, derived_from=dict(run=run_name, md5=nsrc[f"NEG2_{basis}.json"]), rows=rows), fh, indent=1)
        neg2_rows += rows
    _write_final(out_dir, inv, code, settings, controls, neg2_rows, summaries, ks, bases, extra, dict(slice=None), t0,
                 prov_extra=dict(derived_from=dict(run=run_name, note=source_note, md5=nsrc)))
    log(f"all done in {time.time() - t0:.0f} s")
    return summaries


def _append_pair_columns(src, dst, header, cws, n_rows, chunk=100_000):
    """Copy the stored pair rows as text and append the restricted best columns (row order of the stored table)."""
    with gzip.open(src, "rt", encoding="utf-8", newline="") as fi, gzip.open(dst, "wt", encoding="utf-8", newline="\n") as fo:
        fo.write(header)
        line = fi.readline()
        while line.startswith("#"):
            line = fi.readline()
        for r0 in range(0, max(n_rows, 1), chunk):
            rows = np.arange(r0, min(r0 + chunk, n_rows))
            new = pd.DataFrame(restricted_pair_columns(cws, rows, COPY_FLAGS)).to_csv(sep="\t", index=False, lineterminator="\n", na_rep="NA").splitlines()
            if r0 == 0:
                fo.write(line.rstrip("\r\n") + "\t" + new[0] + "\n")
            for x in new[1:]:
                line = fi.readline()
                if not line:
                    raise RuntimeError(f"{src}: fewer rows than expected")
                fo.write(line.rstrip("\r\n") + "\t" + x + "\n")
        if fi.readline():
            raise RuntimeError(f"{src}: more rows than expected")
