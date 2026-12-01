"""Core of the nucleotide k-mer engine: 2-bit encoding, exact canonical k-mers as rolling integers, scans, FASTA access.

Conventions (identical to the pilots W35 `w35_common.py`, U1d `kmer_lib.py`, 5S `kmerlib.py`, so integers and strings map 1:1):
  A=0 C=1 G=2 T=3, first base most significant, canonical = min(forward, reverse complement) = jellyfish -C / KMC order.
  Only A C G T (either case) are bases. N, every IUPAC code, U, gaps and any other byte are invalid: a window that
  contains one invalid symbol never produces a k-mer.
k is 1..32 (one uint64). The hot loops are numpy only: 32-base words are built by doubling (1, 2, 4, 8, 16, 32 bases,
in the smallest integer type that holds them) and every k-mer is read out of its 32-base word, so a k-mer array
costs about nine 64-bit passes instead of 2k (generalises the 8-mer trick of `w35_common.kmers_canonical_fast`,
which is k = 31 only). Chunks are scanned in parallel threads (numpy releases the GIL); results do not depend on
the chunk size or the number of threads.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os

import numpy as np

U64 = np.uint64
MAX_K = 32

_LUT = np.full(256, 4, dtype=np.uint8)
for _c, _v in zip(b"ACGTacgt", [0, 1, 2, 3, 0, 1, 2, 3]):
    _LUT[_c] = _v
_COMP = str.maketrans("ACGTacgt", "TGCAtgca")
_ACGT = np.frombuffer(b"ACGT", np.uint8)
_HMUL = U64(0x9E3779B97F4A7C15)


def revcomp(s: str) -> str:
    return s.translate(_COMP)[::-1]


def as_bytes(seq) -> bytes:
    if isinstance(seq, str):
        return seq.encode("latin-1", "replace")
    return bytes(seq)


def encode(seq) -> np.ndarray:
    """str / bytes -> uint8 codes (0-3; 4 = not a base)."""
    return _LUT[np.frombuffer(as_bytes(seq), dtype=np.uint8)]


def check_k(k: int):
    if not (1 <= int(k) <= MAX_K):
        raise ValueError(f"k = {k} not supported: this engine holds a k-mer in one uint64 (1 <= k <= {MAX_K})")


def _words32(c: np.ndarray, rev: bool) -> np.ndarray:
    """32-base words by doubling (1 -> 2 -> 4 in uint8, 8 in uint16, 16 in uint32, 32 in uint64).
    forward: word[i] = bases i..i+31, base i most significant. rev: word[i] = same bases, base i least significant
    (give the complemented codes to obtain the reverse complement). Output length len(c) - 31."""
    a = c
    for p, dt in ((1, np.uint8), (2, np.uint8), (4, np.uint16), (8, np.uint32)):
        if a.dtype != dt:
            a = a.astype(dt)
        hi, lo = a[:-p], a[p:]
        a = (hi | (lo << dt(2 * p))) if rev else ((hi << dt(2 * p)) | lo)
    hi, lo = a[:-16], a[16:]
    if rev:
        out = lo.astype(U64)
        out <<= U64(32)
        np.bitwise_or(out, hi, out=out)
    else:
        out = hi.astype(U64)
        out <<= U64(32)
        np.bitwise_or(out, lo, out=out)
    return out


def canonical_kmers(codes: np.ndarray, k: int):
    """codes (uint8, 0-3, >3 invalid) -> (canonical uint64 per window, valid bool per window); length L - k + 1.

    Every window is read out of a 32-base word: forward k-mer = word >> 2(32 - k), reverse complement = the low 2k
    bits of the reversed complemented word; the sequence is padded with 32 - k bases that are shifted / masked out."""
    check_k(k)
    L = codes.shape[0]
    n = L - k + 1
    if n <= 0:
        return np.zeros(0, U64), np.zeros(0, bool)
    cs = np.zeros(L + 1, np.int32)
    np.cumsum(codes > 3, out=cs[1:])
    valid = (cs[k:] - cs[:n]) == 0
    pad = 32 - k
    c = np.zeros(L + pad, np.uint8)
    np.bitwise_and(codes, 3, out=c[:L])
    f = _words32(c, False)
    if pad:
        f >>= U64(2 * pad)
    np.subtract(3, c, out=c)
    r = _words32(c, True)
    if pad:
        r &= U64((1 << (2 * k)) - 1)
    np.minimum(f, r, out=f)
    return f, valid


def forward_kmers(codes: np.ndarray, k: int):
    """codes -> (forward-strand k-mer integer per window, valid bool per window). Half the passes of
    canonical_kmers: used for membership tests against a table that holds both orientations (bait extraction)."""
    check_k(k)
    L = codes.shape[0]
    n = L - k + 1
    if n <= 0:
        return np.zeros(0, U64), np.zeros(0, bool)
    cs = np.zeros(L + 1, np.int32)
    np.cumsum(codes > 3, out=cs[1:])
    valid = (cs[k:] - cs[:n]) == 0
    pad = 32 - k
    c = np.zeros(L + pad, np.uint8)
    np.bitwise_and(codes, 3, out=c[:L])
    f = _words32(c, False)
    if pad:
        f >>= U64(2 * pad)
    return f, valid


def kmers_of(seq, k: int):
    """Sequence -> (canonical k-mers of the valid windows, their 0-based start positions)."""
    km, ok = canonical_kmers(encode(seq), k)
    pos = np.flatnonzero(ok)
    return km[pos], pos


def revcomp_int(x, k: int) -> np.ndarray:
    """Reverse complement of forward k-mer integers (vectorised)."""
    x = ~np.asarray(x, U64)
    m2, m4 = U64(0x3333333333333333), U64(0x0F0F0F0F0F0F0F0F)
    x = ((x >> U64(2)) & m2) | ((x & m2) << U64(2))
    x = ((x >> U64(4)) & m4) | ((x & m4) << U64(4))
    x = x.byteswap()
    return x >> U64(64 - 2 * k)


def canonical_int(x, k: int) -> np.ndarray:
    x = np.asarray(x, U64)
    return np.minimum(x, revcomp_int(x, k))


def kmers_from_strings(strings, k: int, canonical: bool = True) -> np.ndarray:
    """List of k-long ACGT strings -> uint64 (canonical by default). Raises on a wrong length or a non-base."""
    strings = list(strings)
    if not strings:
        return np.zeros(0, U64)
    check_k(k)
    if any(len(s) != k for s in strings):
        raise ValueError("every string must have length k")
    b = _LUT[np.frombuffer("".join(strings).encode("latin-1", "replace"), np.uint8)].reshape(len(strings), k)
    if (b > 3).any():
        raise ValueError("a marker string holds a symbol that is not A, C, G or T")
    v = np.zeros(len(strings), U64)
    for j in range(k):
        v <<= U64(2)
        v |= b[:, j].astype(U64)
    return canonical_int(v, k) if canonical else v


def _bases(v, k: int) -> np.ndarray:
    sh = np.arange(2 * (k - 1), -1, -2, dtype=U64)
    return ((np.asarray(v, U64)[:, None] >> sh[None, :]) & U64(3)).astype(np.uint8)


def decode_kmers(v, k: int) -> np.ndarray:
    """uint64 k-mers -> array of str."""
    v = np.asarray(v, U64)
    if v.size == 0:
        return np.zeros(0, dtype=f"U{k}")
    return _ACGT[_bases(v, k)].view(f"S{k}").ravel().astype(str)


def gc_count(v, k: int) -> np.ndarray:
    """Integer number of G + C in each k-mer (codes 1 and 2 = the two bits differ)."""
    v = np.asarray(v, U64)
    x = (v ^ (v >> U64(1))) & U64(0x5555555555555555)
    return np.bitwise_count(x).astype(np.int16)


def complexity(v, k: int):
    """(longest single-base run, number of distinct overlapping 2-mers) per k-mer."""
    v = np.asarray(v, U64)
    if v.size == 0:
        return np.zeros(0, np.int16), np.zeros(0, np.int16)
    b = _bases(v, k)
    run = np.ones(v.size, np.int16)
    cur = np.ones(v.size, np.int16)
    seen = np.zeros(v.size, np.uint16)
    for j in range(1, k):
        same = b[:, j] == b[:, j - 1]
        cur = np.where(same, cur + 1, 1).astype(np.int16)
        np.maximum(run, cur, out=run)
        seen |= (np.uint16(1) << (b[:, j - 1].astype(np.uint16) * np.uint16(4) + b[:, j].astype(np.uint16)))
    return run, np.bitwise_count(seen).astype(np.int16)


def tracts(keys, pos, k: int, block: int = 0):
    """Group markers into independent diagnostic tracts and regions (spec 31 section 3).

    Inside one key (= one anchor copy of one group), markers whose windows overlap (start positions < k apart,
    chained) form one TRACT: words that tag one variant are one tract. A long tract (a stretch of unique sequence)
    is cut into REGIONS of `block` start positions (block = 0: region = tract), because words closer than a read
    length share reads and are not independent read evidence.
    Returns, aligned to the input: (tract start, region start, bool = member of the greedy subset of markers
    >= k bp apart inside the tract, i.e. the historical `nonoverlap` count of W35 / M129)."""
    keys, pos = np.asarray(keys, np.int64), np.asarray(pos, np.int64)
    n = keys.size
    start, nonov = np.zeros(n, np.int64), np.zeros(n, bool)
    if n == 0:
        return start, start.copy(), nonov
    o = np.lexsort((pos, keys))
    g, p = keys[o], pos[o]
    brk = np.r_[True, (g[1:] != g[:-1]) | (p[1:] - p[:-1] >= k)]
    ts = p[np.maximum.accumulate(np.where(brk, np.arange(n), 0))]
    start[o] = ts
    region = start.copy()
    if block and block > 0:
        region[o] = ts + ((p - ts) // block) * block
    last = 0
    keep = np.zeros(n, bool)
    pl, bl = p.tolist(), brk.tolist()
    for i in range(n):
        if bl[i] or pl[i] - last >= k:
            keep[i] = True
            last = pl[i]
    nonov[o] = keep
    return start, region, nonov


# ----------------------------------------------------------------------------------------------- candidate index

class KmerIndex:
    """Sorted unique candidate k-mers plus a one-hash prefilter (the bitmap idea of `w35_common.bitmap_build`).

    lookup(km) returns, for every k-mer of `km` that is a candidate, (its position in `km`, its index in `kmers`).
    Exact: the prefilter only removes non-candidates before the binary search.
    """

    def __init__(self, kmers):
        self.kmers = np.unique(np.asarray(kmers, U64))
        n = self.kmers.size
        bits = int(min(28, max(16, np.ceil(np.log2(max(n, 1) * 16)))))
        self._shift = U64(64 - bits)
        self._bm = np.zeros(1 << bits, bool)
        if n:
            self._bm[((self.kmers * _HMUL) >> self._shift).astype(np.intp)] = True

    def __len__(self):
        return self.kmers.size

    def lookup(self, km):
        n = self.kmers.size
        if n == 0 or km.size == 0:
            e = np.zeros(0, np.intp)
            return e, e
        maybe = np.flatnonzero(self._bm[((km * _HMUL) >> self._shift).astype(np.intp)])
        if maybe.size == 0:
            return maybe, maybe
        q = km[maybe]
        if q.size > 2048:                 # sorted needles: the binary searches walk the table in order (same result, faster)
            o = np.argsort(q)
            idx = np.empty(q.size, np.intp)
            idx[o] = np.searchsorted(self.kmers, q[o])
        else:
            idx = np.searchsorted(self.kmers, q)
        idx[idx >= n] = n - 1
        hit = self.kmers[idx] == q
        return maybe[hit], idx[hit]


class ScanResult:
    def __init__(self, n):
        self.counts = np.zeros(n, np.int64)
        self.hit_idx, self.hit_contig, self.hit_pos = [], [], []
        self.contigs, self.lengths = [], []
        self.n_sequences = 0
        self.n_bases = 0

    def finish(self):
        cat = lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt)
        self.hit_idx = cat(self.hit_idx, np.int64)
        self.hit_contig = cat(self.hit_contig, np.int32)
        self.hit_pos = cat(self.hit_pos, np.int64)
        return self


DEFAULT_THREADS = max(1, min(8, os.cpu_count() or 1))
_POOLS = {}


def _pool(threads):
    from concurrent.futures import ThreadPoolExecutor
    if threads not in _POOLS:
        _POOLS[threads] = ThreadPoolExecutor(max_workers=threads)
    return _POOLS[threads]


def _chunk_hits(codes, k, index):
    """(window positions, candidate indices) of the candidate k-mers in one encoded chunk. numpy releases the GIL in
    these array passes, so chunks run in parallel threads; the result does not depend on the number of threads."""
    km, ok = canonical_kmers(codes, k)
    pos, ci = index.lookup(km)
    if pos.size:
        m = ok[pos]
        pos, ci = pos[m], ci[m]
    return pos, ci


def _map(fn, items, threads):
    if threads <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    return list(_pool(threads).map(fn, items))


def scan_codes(codes, k, index: KmerIndex, res: ScanResult, contig_idx=0, want_pos=True, chunk=1_000_000,
               threads=None):
    """Count the candidates of `index` in one encoded sequence; add to `res`."""
    threads = DEFAULT_THREADS if threads is None else threads
    L = codes.shape[0]
    n = len(index)
    offs = list(range(0, max(1, L - k + 1), chunk))
    for g in range(0, len(offs), max(1, threads) * 4):
        group = offs[g:g + max(1, threads) * 4]
        out = _map(lambda s: _chunk_hits(codes[s:s + chunk + k - 1], k, index), group, threads)
        for s, (pos, ci) in zip(group, out):
            if pos.size:
                res.counts += np.bincount(ci, minlength=n)
                if want_pos:
                    res.hit_idx.append(ci)
                    res.hit_contig.append(np.full(ci.size, contig_idx, np.int32))
                    res.hit_pos.append(pos + s)


def scan_sequences(seq_iter, k, index: KmerIndex, want_pos=True, chunk=1_000_000, log=None, threads=None) -> ScanResult:
    """Scan named sequences (name, bytes/str), e.g. the contigs of a reference. Exact counts + hit positions."""
    check_k(k)
    res = ScanResult(len(index))
    for ci, (name, seq) in enumerate(seq_iter):
        codes = encode(seq)
        res.contigs.append(name)
        res.lengths.append(int(codes.shape[0]))
        res.n_sequences += 1
        res.n_bases += int(codes.shape[0])
        scan_codes(codes, k, index, res, ci, want_pos, chunk, threads)
        if log:
            log(f"  scanned {name} ({codes.shape[0]:,} bp)")
    return res.finish()


class ReadBatch:
    """Reads already joined by 'N' (and already masked) by a reader: data, number of reads, number of bases."""
    __slots__ = ("data", "n_reads", "n_bases")

    def __init__(self, data, n_reads, n_bases):
        self.data, self.n_reads, self.n_bases = data, n_reads, n_bases


def count_read_stream(reads, k, index: KmerIndex, batch_bp=1_000_000, threads=None):
    """Count the candidates of `index` in a stream of read sequences (str or bytes, or ReadBatch objects from a
    reader that masks low-quality bases). Both strands (canonical).

    Reads are concatenated with an 'N' between them (W35 `batched_reads`), so no k-mer spans two reads.
    Returns (counts aligned to index.kmers, n_reads, n_bases)."""
    check_k(k)
    threads = DEFAULT_THREADS if threads is None else threads
    n = len(index)
    counts = np.zeros(n, np.int64)
    n_reads = n_bases = 0
    buf, size, batches = [], 0, []

    def flush():
        for _pos, ci in _map(lambda b: _chunk_hits(encode(b), k, index), batches, threads):
            if ci.size:
                counts[:] += np.bincount(ci, minlength=n)
        batches.clear()

    for r in reads:
        if r is None:
            continue
        if isinstance(r, ReadBatch):
            n_reads += r.n_reads
            n_bases += r.n_bases
            if r.data:
                batches.append(r.data)
                if len(batches) >= max(1, threads) * 2:
                    flush()
            continue
        b = as_bytes(r)
        if not b:
            continue
        buf.append(b)
        size += len(b) + 1
        n_reads += 1
        n_bases += len(b)
        if size >= batch_bp:
            batches.append(b"N".join(buf))
            buf, size = [], 0
            if len(batches) >= max(1, threads) * 2:
                flush()
    if buf:
        batches.append(b"N".join(buf))
    if batches:
        flush()
    return counts, n_reads, n_bases


# ----------------------------------------------------------------------------------------------- FASTA access

def read_fai(path):
    """.fai of a FASTA -> {contig: (length, offset, line_bases, line_width)} in file order, or None when absent."""
    f = path + ".fai"
    if not os.path.exists(f):
        return None
    fai = {}
    with open(f) as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 5:
                fai[p[0]] = (int(p[1]), int(p[2]), int(p[3]), int(p[4]))
    return fai


def fetch(path, fai, contig, start, end) -> bytes:
    """0-based half-open [start, end) from an indexed FASTA (case kept). Same arithmetic as `w35_common.fetch`."""
    length, offset, lb, lw = fai[contig]
    start = max(0, int(start))
    end = min(length, int(end))
    if end <= start:
        return b""
    with open(path, "rb") as fh:
        fh.seek(offset + (start // lb) * lw + start % lb)
        raw = fh.read((offset + (end // lb) * lw + end % lb) - (offset + (start // lb) * lw + start % lb))
    return raw.replace(b"\n", b"").replace(b"\r", b"")


def iter_fasta(path):
    """Yield (name, sequence bytes) of a FASTA (.gz accepted). Uses the .fai for whole-contig reads when present."""
    path = str(path)
    fai = None if path.endswith(".gz") else read_fai(path)
    if fai:
        for name, (length, _o, _lb, _lw) in fai.items():
            yield name, fetch(path, fai, name, 0, length)
        return
    op = gzip.open if path.endswith(".gz") else open
    name, parts = None, []
    with op(path, "rb") as fh:
        for line in fh:
            if line.startswith(b">"):
                if name is not None:
                    yield name, b"".join(parts)
                name = line[1:].split()[0].decode() if len(line) > 1 and line[1:].split() else ""
                parts = []
            else:
                parts.append(line.rstrip(b"\r\n"))
    if name is not None:
        yield name, b"".join(parts)


def read_fasta_dict(path) -> dict:
    return {n: s.decode("latin-1") for n, s in iter_fasta(path)}


def read_bed(path):
    """BED -> list of (contig, start0, end, name). Lines starting with #, track or browser are skipped."""
    out = []
    with open(path) as fh:
        for line in fh:
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            p = line.rstrip("\r\n").split("\t")
            out.append((p[0], int(p[1]), int(p[2]), p[3] if len(p) > 3 else ""))
    return out


# ----------------------------------------------------------------------------------------------- file names

def safe_name(name: str) -> str:
    """File-name stem that is safe on a case-insensitive file system (Windows): characters outside [A-Za-z0-9._-]
    become '_', and a name that holds an upper-case letter gets '~' + 6 hex digits of the hash of the EXACT name,
    so `EDTA_unknown` and `EDTA_Unknown` never land in one file (5S request R4)."""
    name = str(name)
    stem = "".join(ch if (ch.isalnum() and ch.isascii()) or ch in "._-" else "_" for ch in name) or "unnamed"
    if stem != stem.lower() or stem != name:
        stem += "~" + hashlib.sha1(name.encode("utf-8")).hexdigest()[:6]
    return stem


def check_case_clash(names, what="name"):
    """Raise when two different names are equal without case (they would be one file on Windows)."""
    seen = {}
    for n in names:
        low = str(n).lower()
        if low in seen and seen[low] != str(n):
            raise ValueError(f"{what}s '{seen[low]}' and '{n}' differ only by case: they are the same file on Windows; "
                             "rename one (or use core.safe_name for file stems)")
        seen[low] = str(n)


# ----------------------------------------------------------------------------------------------- hashing

def sha256_bytes(*chunks) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c if isinstance(c, (bytes, bytearray, memoryview)) else str(c).encode())
        h.update(b"\x1f")
    return h.hexdigest()


def sha256_file(path, memo_dir=None) -> str:
    """sha256 of a file. With memo_dir, the digest is remembered per (absolute path, size, mtime_ns)."""
    path = os.path.abspath(str(path))
    st = os.stat(path)
    key = f"{path}|{st.st_size}|{st.st_mtime_ns}"
    memo_file = os.path.join(memo_dir, "file_fingerprints.json") if memo_dir else None
    memo = {}
    if memo_file and os.path.exists(memo_file):
        with open(memo_file) as fh:
            memo = json.load(fh)
        if key in memo:
            return memo[key]
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    digest = h.hexdigest()
    if memo_file:
        os.makedirs(memo_dir, exist_ok=True)
        memo[key] = digest
        with open(memo_file, "w") as fh:
            json.dump(memo, fh, indent=1, sort_keys=True)
    return digest


def kmer_set_hash(kmers, k) -> str:
    a = np.unique(np.asarray(kmers, U64))
    return sha256_bytes(f"k={k}", a.tobytes())
