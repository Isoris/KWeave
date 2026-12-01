"""Read sources for count_reads(), with an explicit read policy.

A read source is any iterable of sequences (str / bytes) or of core.ReadBatch objects, with a `source_id` string
and a `policy` (ReadPolicy). The policy is part of the cache identity: counts made under another policy are
never reused.

ReadPolicy   min_base_quality (a base below it becomes N, so it breaks every k-mer window that covers it),
             drop_flags (default 0x900 = secondary + supplementary), keep_duplicates (default True, the W25 rule
             for tandem arrays; False drops flag 0x400), pair_policy ('both' = each mate is an independent read;
             'first_only' = read 1 and unpaired reads).
FastxSource  FASTA / FASTQ, plain or .gz (pure Python). The quality filter needs FASTQ (Phred+33).
BamSource    BAM through the pure-Python reader nkmer.bamio (default), or pysam when it is installed and asked
             for (backend='pysam'). Unmapped reads and every MAPQ are kept (5S / array reads may map anywhere).
CramSource   interface only: CRAM needs its reference and a codec stack. It raises with the approved routes.
No read set is opened by importing this module.
"""
from __future__ import annotations

import gzip
import os
from dataclasses import dataclass

import numpy as np

from . import bamio, core


@dataclass(frozen=True)
class ReadPolicy:
    min_base_quality: int = 0
    drop_flags: int = 0x900
    keep_duplicates: bool = True
    pair_policy: str = "both"
    require_flags: int = 0        # F-C07b: only records with ALL these bits (0x400 = a duplicates-only stream)

    def __post_init__(self):
        if self.pair_policy not in ("both", "first_only"):
            raise ValueError("pair_policy is 'both' or 'first_only'")
        if self.require_flags & self.drop_flags:
            raise ValueError("require_flags and drop_flags share a bit: no record can pass")
        if self.require_flags & 0x400 and not self.keep_duplicates:
            raise ValueError("require_flags asks for duplicates but keep_duplicates is False: no record can pass")

    @classmethod
    def from_settings(cls, S):
        return cls(S.min_base_quality, S.drop_flags, S.keep_duplicates, S.pair_policy, getattr(S, "require_flags", 0))

    def key(self) -> str:
        """Text that enters the cache identity. require_flags = 0 adds nothing, so stores written before the field
        existed keep their identity."""
        return (f"minQ={self.min_base_quality}|drop=0x{self.drop_flags:x}|dup={'keep' if self.keep_duplicates else 'drop'}"
                f"|pair={self.pair_policy}" + (f"|require=0x{self.require_flags:x}" if self.require_flags else ""))

    def flag_key(self) -> str:
        """The flag part of the policy (everything except the base-quality threshold)."""
        return self.key().split("|", 1)[1]

    def skip(self, flag: int) -> bool:
        if flag & self.drop_flags:
            return True
        if self.require_flags and (flag & self.require_flags) != self.require_flags:
            return True
        if not self.keep_duplicates and flag & 0x400:
            return True
        return self.pair_policy == "first_only" and bool(flag & 0x80)


def have_pysam() -> bool:
    try:
        import pysam  # noqa: F401
        return True
    except Exception:
        return False


def file_fingerprint(path) -> str:
    """Cheap identity of a read file: name, size and modification time (no content hash of a multi-GB file)."""
    st = os.stat(path)
    return f"{os.path.basename(str(path))}|{st.st_size}|{st.st_mtime_ns}"


def mask_low_quality(records, min_q, offset=0, batch_reads=5000):
    """records: iterable of (sequence bytes, quality bytes). Yields core.ReadBatch: reads joined by 'N', every base
    with quality < min_q replaced by 'N'. A read without stored qualities (BAM 0xFF, or empty) is left unmasked."""
    seqs, quals, n, nb = [], [], 0, 0

    def flush():
        s = np.frombuffer(b"N".join(seqs), np.uint8).copy()
        q = np.frombuffer(b"\xff".join(quals), np.uint8)
        s[q < min_q + offset] = 78
        return core.ReadBatch(s.tobytes(), n, nb)

    for seq, qual in records:
        if not seq:
            continue
        if qual is None or len(qual) != len(seq):
            qual = b"\xff" * len(seq)
        seqs.append(seq)
        quals.append(qual)
        n += 1
        nb += len(seq)
        if n >= batch_reads:
            yield flush()
            seqs, quals, n, nb = [], [], 0, 0
    if seqs:
        yield flush()


def iter_fastx(path, with_quality=False):
    """Yield the sequences (bytes) of a FASTA or FASTQ file (.gz accepted); with_quality: (sequence, quality bytes).
    FASTQ is read as 4-line records."""
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rb") as fh:
        first = fh.readline()
        if not first:
            return
        if first.startswith(b"@"):
            while first:
                seq = fh.readline().strip()
                fh.readline()
                qual = fh.readline().strip()
                if seq:
                    yield (seq, qual) if with_quality else seq
                first = fh.readline()
        elif first.startswith(b">"):
            if with_quality:
                raise ValueError(f"{path}: a base-quality filter needs FASTQ, this is FASTA")
            parts = []
            for line in fh:
                if line.startswith(b">"):
                    if parts:
                        yield b"".join(parts)
                    parts = []
                else:
                    parts.append(line.strip())
            if parts:
                yield b"".join(parts)
        else:
            raise ValueError(f"{path}: not FASTA or FASTQ (first byte {first[:1]!r})")


class FastxSource:
    """FASTA / FASTQ files. Flags do not exist here: only min_base_quality of the policy acts (Phred+33)."""

    def __init__(self, paths, sample="", policy: ReadPolicy = None, read_source=None):
        self.paths = [paths] if isinstance(paths, (str, os.PathLike)) else list(paths)
        self.policy = policy or ReadPolicy()
        self.read_source = read_source      # F-C07c: declared by the caller (full = every read of the run); None = not declared
        self.source_id = f"fastx|{sample}|" + "|".join(file_fingerprint(p) for p in self.paths)

    def __iter__(self):
        for p in self.paths:
            if self.policy.min_base_quality > 0:
                yield from mask_low_quality(iter_fastx(p, True), self.policy.min_base_quality, 33)
            else:
                yield from iter_fastx(p)

    def __call__(self):
        return iter(self)


class BamSource:
    """Sequences of a BAM under a ReadPolicy. All reads of the file (mapped and unmapped, every MAPQ)."""

    def __init__(self, path, sample="", policy: ReadPolicy = None, backend="python", require_eof=True, read_source=None):
        self.path, self.policy, self.backend, self.require_eof = str(path), policy or ReadPolicy(), backend, require_eof
        self.read_source = read_source      # F-C07c: a BAM may be a region slice: the caller declares full / regions
        if self.path.lower().endswith(".cram"):
            raise ValueError("this is a CRAM: use CramSource (interface only) or convert through an approved route")
        self.source_id = f"bam|{sample}|{file_fingerprint(self.path)}"
        self.n_seen = self.n_skipped = 0

    def records(self):
        """(sequence, quality) of the reads the policy keeps."""
        self.n_seen = self.n_skipped = 0
        if self.backend == "pysam":
            import pysam  # pragma: no cover - not installed on this machine
            with pysam.AlignmentFile(self.path, check_sq=False) as fh:  # pragma: no cover
                for r in fh.fetch(until_eof=True):
                    self.n_seen += 1
                    if self.policy.skip(r.flag) or r.query_sequence is None:
                        self.n_skipped += 1
                        continue
                    q = r.query_qualities
                    yield r.query_sequence.encode(), (bytes(q) if q is not None else None)
            return
        _header, recs = bamio.read_bam(self.path, self.require_eof)
        skip = self.policy.skip
        for flag, seq, qual, _name in recs:
            self.n_seen += 1
            if skip(flag) or not seq:
                self.n_skipped += 1
                continue
            yield seq, qual

    def __iter__(self):
        if self.policy.min_base_quality > 0:
            yield from mask_low_quality(self.records(), self.policy.min_base_quality, 0)
        else:
            for seq, _q in self.records():
                yield seq

    def __call__(self):
        return iter(self)


class BamRecordSource:
    """Positional records (bamio.Rec: flag, reference, position, MAPQ, CIGAR, sequence, qualities) of a BAM for
    stream.scan_records, the depth estimator and spanning_reads. A BAM slice made with `samtools view -b` on regions
    is declared with read_source='regions' (or 'regions+unmapped'): the engine cannot see that from the file."""

    def __init__(self, path, sample="", drop_flags=0x900, require_flags=0, read_source="full", require_eof=True):
        self.path, self.require_eof = str(path), require_eof
        self.stream_drop_flags, self.stream_require_flags, self.read_source = drop_flags, require_flags, read_source
        self.source_id = f"bam|{sample}|{file_fingerprint(self.path)}|drop=0x{drop_flags:x}|{read_source}"
        self.header = None
        self.n_records = 0

    def records(self):
        self.header, recs = bamio.read_bam_records(self.path, self.require_eof)
        self.n_records = 0
        d, q = self.stream_drop_flags, self.stream_require_flags
        for r in recs:
            if r[0] & d or (q and (r[0] & q) != q):
                continue
            self.n_records += 1
            yield r

    def __call__(self):
        return self.records()


def __getattr__(name):
    # CramSource lives in cramsource.py (F-C07b: one samtools pipeline; full / regions / regions+unmapped).
    if name == "CramSource":
        from .cramsource import CramSource
        return CramSource
    raise AttributeError(name)
