"""Pure-Python BGZF + BAM record reader (standard library zlib + struct), and a minimal BAM writer for tests.

Why: on this Windows machine no native reader is installed (pysam, samtools, htslib: checked 2026-11-29) and WSL is
not allowed without the author's go. This reader needs nothing installed. It reads unaligned or aligned BAM and
gives, per record: flag, sequence (bytes, as stored: reads on the reverse strand are stored reverse-complemented,
which does not matter for canonical k-mers), base qualities (raw Phred bytes; 0xFF = no quality stored).
It checks every BGZF block (gzip magic, BC subfield, CRC32, uncompressed size) and the BGZF end-of-file block:
a truncated file or a missing / damaged EOF block raises BamFormatError (no partial count is returned silently).
CRAM is NOT read here: it needs its reference and a codec stack (rANS, etc.); CRAM goes through an approved route
(Galaxy, or samtools under WSL only with the author's go) and enters as BAM / FASTQ or as a sequence stream.
"""
from __future__ import annotations

import binascii
import re
import struct
import zlib

EOF_BLOCK = bytes.fromhex("1f8b08040000000000ff0600424302001b0003000000000000000000")
_NT16 = b"=ACMGRSVTWYHKDBN"
_HEX2NT = bytes.maketrans(b"0123456789abcdef", _NT16)
_CORE = struct.Struct("<iiBBHHHiiii")


class BamFormatError(ValueError):
    pass


def bgzf_blocks(fh, require_eof=True):
    """Yield the uncompressed data of each BGZF block of an open binary file."""
    last_empty = False
    seen = False
    while True:
        head = fh.read(12)
        if not head:
            break
        seen = True
        if len(head) < 12:
            raise BamFormatError("truncated BGZF block header")
        id1, id2, cm, flg, _mtime, _xfl, _os, xlen = struct.unpack("<BBBBIBBH", head)
        if (id1, id2, cm) != (31, 139, 8) or not flg & 4:
            raise BamFormatError("not a BGZF block (gzip magic / extra field missing): not a BAM, or a damaged file")
        extra = fh.read(xlen)
        if len(extra) < xlen:
            raise BamFormatError("truncated BGZF extra field")
        bsize, i = None, 0
        while i + 4 <= xlen:
            si1, si2, slen = extra[i], extra[i + 1], struct.unpack_from("<H", extra, i + 2)[0]
            if si1 == 66 and si2 == 67 and slen == 2:
                bsize = struct.unpack_from("<H", extra, i + 4)[0]
            i += 4 + slen
        if bsize is None:
            raise BamFormatError("gzip member without the BGZF 'BC' subfield")
        n = bsize - xlen - 19
        body = fh.read(n + 8)
        if n < 0 or len(body) < n + 8:
            raise BamFormatError("truncated BGZF block (file cut inside a block)")
        crc, isize = struct.unpack_from("<II", body, n)
        try:
            data = zlib.decompress(body[:n], -15)
        except zlib.error as e:
            raise BamFormatError(f"BGZF block does not inflate: {e}") from e
        if len(data) != isize or (zlib.crc32(data) & 0xFFFFFFFF) != crc:
            raise BamFormatError("BGZF block fails its CRC32 / size check")
        last_empty = isize == 0
        if data:
            yield data
    if not seen:
        raise BamFormatError("empty file")
    if require_eof and not last_empty:
        raise BamFormatError("no BGZF end-of-file block: the file is truncated or was not closed")


class _Buffer:
    def __init__(self, blocks):
        self.blocks, self.buf, self.off = blocks, b"", 0

    def need(self, n):
        """Make n bytes available from the current offset; False at a clean end of data."""
        while len(self.buf) - self.off < n:
            nxt = next(self.blocks, None)
            if nxt is None:
                if len(self.buf) - self.off == 0:
                    return False
                raise BamFormatError("BAM data ends inside a record")
            self.buf = self.buf[self.off:] + nxt
            self.off = 0
        return True

    def take(self, n):
        if not self.need(n):
            raise BamFormatError("BAM data ends inside the header")
        b = self.buf[self.off:self.off + n]
        self.off += n
        return b


def read_bam(path, require_eof=True):
    """Open a BAM. Returns (header, records): header = {'text': str, 'references': [(name, length)]}; records =
    generator of (flag, sequence bytes, quality bytes, read name bytes). For placement (reference, position, MAPQ,
    CIGAR) use read_bam_records."""
    header, raw = _read_bam_raw(path, require_eof)
    return header, ((flag, seq, qual, name) for _r, _p, _m, _c, flag, seq, qual, name in raw)


def _read_bam_raw(path, require_eof=True):
    """(header, generator of (ref_id, pos0, mapq, cigar uint32 tuple, flag, seq, qual, name))."""
    fh = open(path, "rb")
    buf = _Buffer(bgzf_blocks(fh, require_eof))
    try:
        if buf.take(4) != b"BAM\x01":
            raise BamFormatError("BGZF file without the BAM magic")
        text = buf.take(struct.unpack("<i", buf.take(4))[0]).rstrip(b"\x00").decode("utf-8", "replace")
        refs = []
        for _ in range(struct.unpack("<i", buf.take(4))[0]):
            name = buf.take(struct.unpack("<i", buf.take(4))[0]).rstrip(b"\x00").decode()
            refs.append((name, struct.unpack("<i", buf.take(4))[0]))
    except Exception:
        fh.close()
        raise

    def records():
        try:
            while buf.need(4):
                size = struct.unpack_from("<i", buf.buf, buf.off)[0]
                if size < 32:
                    raise BamFormatError("BAM record shorter than its fixed part")
                if not buf.need(4 + size):
                    raise BamFormatError("BAM data ends inside a record")
                b, o = buf.buf, buf.off + 4
                ref_id, pos, l_name, mq, _bin, n_cig, flag, l_seq, _nr, _np, _tl = _CORE.unpack_from(b, o)
                cig = struct.unpack_from(f"<{n_cig}I", b, o + 32 + l_name) if n_cig else ()
                p = o + 32 + l_name + 4 * n_cig
                nb = (l_seq + 1) // 2
                if p + nb + l_seq > o + size:
                    raise BamFormatError("BAM record fields exceed the record size")
                seq = binascii.hexlify(b[p:p + nb]).translate(_HEX2NT)[:l_seq]
                yield ref_id, pos, mq, cig, flag, seq, bytes(b[p + nb:p + nb + l_seq]), bytes(b[o + 32:o + 32 + l_name - 1])
                buf.off = o + size
        finally:
            fh.close()
    return dict(text=text, references=refs), records()


# ------------------------------------------------------------------------------------------------ positional records (F-C07b)

class Rec(tuple):
    """One alignment record with its placement: (flag, ref, pos0, mapq, cigar, seq, qual, name).
    ref = reference NAME ('*' when unplaced), pos0 = 0-based leftmost reference position (-1 when unplaced),
    cigar = tuple of (op letter, length) (empty when '*'), seq / qual = bytes (qual None when not stored). BAM
    qualities are raw Phred, SAM-text qualities are Phred+33: the class attribute `qual_offset` says which."""
    __slots__ = ()
    qual_offset = 0

    flag = property(lambda s: s[0])
    ref = property(lambda s: s[1])
    pos0 = property(lambda s: s[2])
    mapq = property(lambda s: s[3])
    cigar = property(lambda s: s[4])
    seq = property(lambda s: s[5])
    qual = property(lambda s: s[6])
    name = property(lambda s: s[7])

    @property
    def end(self):
        """0-based exclusive reference end (pos0 + reference-consuming CIGAR length); -1 when unplaced."""
        return self[2] + ref_length(self[4]) if self[2] >= 0 else -1

    @property
    def clips(self):
        """(clipped bases at the left end, at the right end), soft + hard."""
        return clip_lengths(self[4])


class RecText(Rec):
    """Record parsed from SAM text: qualities are Phred+33 characters."""
    __slots__ = ()
    qual_offset = 33


_CIGAR_OPS = "MIDNSHP=X"
_REF_OPS = frozenset("MDN=X")
_CIG_RE = re.compile(r"(\d+)([MIDNSHP=X])")


def parse_cigar(text):
    """SAM CIGAR text (bytes or str) -> tuple of (op letter, length); '*' -> ()."""
    if isinstance(text, bytes):
        text = text.decode()
    if not text or text == "*":
        return ()
    out = tuple((m.group(2), int(m.group(1))) for m in _CIG_RE.finditer(text))
    if sum(len(str(n)) + 1 for _o, n in out) != len(text):
        raise BamFormatError(f"CIGAR not understood: {text!r}")
    return out


def ref_length(cigar):
    return sum(n for op, n in cigar if op in _REF_OPS)


def clip_lengths(cigar):
    left = right = 0
    for op, n in cigar:
        if op in "SH":
            left += n
        else:
            break
    else:
        return left, 0
    for op, n in reversed(cigar):
        if op in "SH":
            right += n
        else:
            break
    return left, right


def aligned_blocks(pos0, cigar):
    """Reference blocks [start, end) covered by aligned bases (M, =, X); D and N split the blocks."""
    out, p, start = [], pos0, None
    for op, n in cigar:
        if op in "M=X":
            if start is None:
                start = p
            p += n
        elif op in "DN":
            if start is not None:
                out.append((start, p))
                start = None
            p += n
    if start is not None:
        out.append((start, p))
    return out


def read_bam_records(path, require_eof=True):
    """Open a BAM with placement. Returns (header, generator of Rec). Same checks as read_bam (BGZF, CRC, EOF)."""
    header, raw = _read_bam_raw(path, require_eof)
    names = [n for n, _l in header["references"]]

    def gen():
        for ref_id, pos, mapq, cig, flag, seq, qual, name in raw:
            if qual and qual[0] == 0xFF:
                qual = None
            yield Rec((flag, names[ref_id] if 0 <= ref_id < len(names) else "*", pos, mapq,
                       tuple((_CIGAR_OPS[c & 15], c >> 4) for c in cig), seq, qual, name))
    return header, gen()


def parse_sam_line(line):
    """One SAM text line (bytes) -> RecText. Accepted layouts (tab separated):
      >= 11 fields  a full SAM line (QNAME FLAG RNAME POS MAPQ CIGAR RNEXT PNEXT TLEN SEQ QUAL ...)
      8 fields      `cut -f1-6,10,11`  = QNAME FLAG RNAME POS MAPQ CIGAR SEQ QUAL
      7 fields      `cut -f2-6,10,11`  = FLAG RNAME POS MAPQ CIGAR SEQ QUAL
      3 fields      `cut -f2,10,11`    = FLAG SEQ QUAL (the three-fish pilot's layout; no placement)
    SEQ '*' gives an empty sequence; QUAL '*' gives None."""
    f = line.rstrip(b"\r\n").split(b"\t")
    n = len(f)
    if n >= 11:
        name, flag, ref, pos, mq, cig, seq, qual = f[0], f[1], f[2], f[3], f[4], f[5], f[9], f[10]
    elif n == 8:
        name, flag, ref, pos, mq, cig, seq, qual = f
    elif n == 7:
        name = b""
        flag, ref, pos, mq, cig, seq, qual = f
    elif n == 3:
        name, ref, pos, mq, cig = b"", b"*", b"0", b"0", b"*"
        flag, seq, qual = f
    else:
        raise BamFormatError(f"SAM text line with {n} fields: expected 3, 7, 8 or >= 11")
    try:
        flag, pos, mq = int(flag), int(pos) - 1, int(mq)
    except ValueError as e:
        raise BamFormatError(f"SAM text line with a non-numeric FLAG / POS / MAPQ: {line[:80]!r}") from e
    if seq == b"*":
        seq = b""
    if qual == b"*" or len(qual) != len(seq):
        qual = None
    return RecText((flag, ref.decode(), pos, mq, parse_cigar(cig), seq, qual, name))


def read_sam_text(lines):
    """Iterable of SAM text lines (bytes; header lines starting with '@' are skipped) -> generator of RecText."""
    for line in lines:
        if not line or line[:1] == b"@" or not line.strip():
            continue
        yield parse_sam_line(line)


def sam_header_sq(text):
    """@SQ lines of a SAM header text -> [(name, length)]."""
    out = []
    for l in text.splitlines():
        if l.startswith("@SQ"):
            d = dict(x.split(":", 1) for x in l.split("\t")[1:] if ":" in x)
            out.append((d.get("SN", ""), int(d.get("LN", -1))))
    return out


def format_sam_line(rec, layout=8):
    """Rec -> SAM text line (bytes): 8 fields (QNAME FLAG RNAME POS MAPQ CIGAR SEQ QUAL) or a full 11-field line."""
    q = rec.qual
    if q is None:
        qt = b"*"
    elif rec.qual_offset == 33:
        qt = q
    else:
        qt = bytes(min(c, 93) + 33 for c in q)
    cig = "".join(f"{n}{op}" for op, n in rec.cigar) or "*"
    f = [rec.name or b"*", str(rec.flag).encode(), rec.ref.encode(), str(rec.pos0 + 1).encode(), str(rec.mapq).encode(),
         cig.encode()]
    if layout != 8:
        f += [b"*", b"0", b"0"]
    return b"\t".join(f + [rec.seq or b"*", qt]) + b"\n"


# ------------------------------------------------------------------------------------------------ writer (tests)

def _bgzf_block(data, level=6):
    c = zlib.compressobj(level, zlib.DEFLATED, -15)
    body = c.compress(data) + c.flush()
    return (struct.pack("<BBBBIBBH", 31, 139, 8, 4, 0, 0, 255, 6) + b"BC" + struct.pack("<HH", 2, len(body) + 25)
            + body + struct.pack("<II", zlib.crc32(data) & 0xFFFFFFFF, len(data)))


def encode_record(name, flag, seq, qual=None, ref_id=-1, pos=-1, mapq=0, cigar=()):
    """One BAM record. seq: str / bytes of IUPAC letters; qual: iterable of Phred ints or None; cigar: [(op, length)]."""
    seq = seq.encode() if isinstance(seq, str) else bytes(seq)
    name = (name.encode() if isinstance(name, str) else bytes(name)) + b"\x00"
    codes = [_NT16.index(bytes([c]).upper()) for c in seq]
    if len(codes) % 2:
        codes.append(0)
    packed = bytes((codes[i] << 4) | codes[i + 1] for i in range(0, len(codes), 2))
    q = bytes([0xFF] * len(seq)) if qual is None else bytes(qual)
    if len(q) != len(seq):
        raise ValueError("quality length differs from sequence length")
    cig = b"".join(struct.pack("<I", (ln << 4) | (_CIGAR_OPS.index(op) if isinstance(op, str) else op)) for op, ln in cigar)
    body = _CORE.pack(ref_id, pos, len(name), mapq, 0, len(cigar), flag, len(seq), -1, -1, 0) + name + cig + packed + q
    return struct.pack("<i", len(body)) + body


def write_bam(path, records, references=(), header_text="@HD\tVN:1.6\tSO:unsorted\n", block_bytes=60000, eof=True):
    """Write a small BAM. records: iterable of dicts / tuples accepted by encode_record (name, flag, seq, qual, ...)."""
    t = header_text.encode()
    data = bytearray(b"BAM\x01" + struct.pack("<i", len(t)) + t + struct.pack("<i", len(references)))
    for name, length in references:
        n = name.encode() + b"\x00"
        data += struct.pack("<i", len(n)) + n + struct.pack("<i", length)
    for r in records:
        data += encode_record(**r) if isinstance(r, dict) else encode_record(*r)
    with open(path, "wb") as fh:
        for i in range(0, len(data), block_bytes):
            fh.write(_bgzf_block(bytes(data[i:i + block_bytes])))
        if eof:
            fh.write(EOF_BLOCK)
    return path
