"""Synthetic PLACED reads for the depth estimator and the region-first / bait-extract tests (round F-C07b).
Nothing here is a biological result.

Reference contig `chrS`: blocks of random sequence with a regional GC gradient (so that a GC-biased coverage
model acts on whole regions), a tandem array of R identical units in the middle, single-copy control windows spread
over the blocks. Sample: the same flanks, the array with CN copies (CN may differ from R: R < CN is a COLLAPSED
reference; CN = 0 is the NEG- absent target), optionally with substitutions in the sample's copies (divergent
copies). Reads: uniform starts, substitution errors, thinned by read GC (coverage model), with qualities.
Placement imitates a mapper: a read inside the array is put on one of the reference copies at random (MAPQ 0 when
more than one placement is possible, 60 when unique); a read that spans a unit junction the reference does not
hold is soft-clipped at the junction; reads in the flanks map uniquely.
"""
from __future__ import annotations

import os

import numpy as np

from . import core
from .bamio import RecText

_ACGT = np.frombuffer(b"ACGT", np.uint8)


def random_seq(rng, n, gc=0.5):
    p = [(1 - gc) / 2, gc / 2, gc / 2, (1 - gc) / 2]
    return _ACGT[rng.choice(4, n, p=p)]


def write_fasta_with_fai(path, contigs: dict, width=60):
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    off, fai = 0, []
    with open(path, "w", newline="\n") as fh:
        for name, seq in contigs.items():
            if not isinstance(seq, str):
                seq = bytes(seq).decode()
            head = f">{name}\n"
            fh.write(head)
            off += len(head)
            fai.append(f"{name}\t{len(seq)}\t{off}\t{width}\t{width + 1}\n")
            for i in range(0, len(seq), width):
                fh.write(seq[i:i + width] + "\n")
            off += len(seq) + (len(seq) + width - 1) // width
    with open(path + ".fai", "w", newline="\n") as fh:
        fh.writelines(fai)
    return path


class ArrayWorld:
    """Reference + truth of one design (unit, flanks, controls); samples are drawn with .sample()."""

    def __init__(self, outdir, seed=20261130, r_reference=1, unit_bp=2000, unit_gc=0.45, n_blocks=60, block_bp=5000,
                 gc_range=(0.30, 0.62), controls_per_block=10, control_bp=200, contig="chrS", extra_contigs=None):
        rng = np.random.default_rng(seed)
        self.rng_seed, self.contig, self.R, self.U = seed, contig, int(r_reference), int(unit_bp)
        self.unit = random_seq(rng, unit_bp, unit_gc)
        gcs = np.linspace(gc_range[0], gc_range[1], n_blocks)
        rng.shuffle(gcs)
        half = n_blocks // 2
        self.left = np.concatenate([random_seq(rng, block_bp, g) for g in gcs[:half]])
        self.right = np.concatenate([random_seq(rng, block_bp, g) for g in gcs[half:]])
        self.A0 = self.left.size
        self.ref = np.concatenate([self.left] + [self.unit] * self.R + [self.right])
        self.A1 = self.A0 + self.R * self.U
        self.controls = []
        step = block_bp // (controls_per_block + 1)
        for b in range(n_blocks):
            base = b * block_bp if b < half else self.A1 + (b - half) * block_bp
            for j in range(controls_per_block):
                s = base + (j + 1) * step - control_bp // 2
                self.controls.append((contig, int(s), int(s + control_bp), f"ctrl_b{b:02d}_{j}"))
        contigs = {contig: self.ref.tobytes().decode()}
        contigs.update(extra_contigs or {})
        self.reference = write_fasta_with_fai(os.path.join(outdir, f"world_R{self.R}_{seed}.fa"), contigs)
        self.target = ("ARRAY", contig, self.A0, self.A1, float(self.R), "unit")

    # -- word sets for the k-mer side
    def unit_words(self, k=31):
        """Canonical words inside one unit (not spanning unit junctions) and their multiplicity in the reference array."""
        km, pos = core.kmers_of(self.unit.tobytes(), k)
        u, first = np.unique(km, return_index=True)
        return u, np.full(u.size, self.R), pos[first]

    def control_words(self, k=31, every=1, with_context=False, flank=60):
        """Canonical words of the control windows (every n-th window). with_context: also the GC class (0..k) of the
        fragment around each word (the word +- flank bases): the class a read-level GC bias acts on."""
        ks, ctx = [], []
        for _c, s, e, _l in self.controls[::every]:
            km, pos = core.kmers_of(self.ref[s:e].tobytes(), k)
            ks.append(km)
            ctx.append(context_gc_class(self.ref, s + pos, k, flank))
        ks, ctx = np.concatenate(ks), np.concatenate(ctx)
        u, first = np.unique(ks, return_index=True)
        return (u, ctx[first]) if with_context else u

    def unit_context_gc(self, k=31, flank=60):
        """Context GC class of the unit words, taken in a tandem context (unit + unit + unit)."""
        tri = np.concatenate([self.unit, self.unit, self.unit])
        km, pos = core.kmers_of(self.unit.tobytes(), k)
        _u, first = np.unique(km, return_index=True)
        return context_gc_class(tri, self.U + pos[first], k, flank)

    def sample(self, cn, depth=30.0, read_len=150, error_rate=0.005, gc_bias=True, divergence=0.0, seed=1, with_quality=True,
               low_quality_share=0.0, duplicate_share=0.0):
        """Placed reads (list of bamio.RecText) of a sample whose array holds `cn` copies.
        depth = single-copy depth of the sample before GC thinning (controls and one copy alike)."""
        rng = np.random.default_rng(self.rng_seed * 1000 + seed + 7919 * int(cn) + int(divergence * 1e4))
        U, R, A0, L = self.U, self.R, self.A0, read_len
        copies = []
        for c in range(cn):
            u = self.unit.copy()
            if divergence and c > 0:
                hit = np.flatnonzero(rng.random(U) < divergence)
                u[hit] = _ACGT[(np.searchsorted(_ACGT, u[hit]) + rng.integers(1, 4, hit.size)) % 4]
            copies.append(u)
        g = np.concatenate([self.left] + copies + [self.right])
        S1 = A0 + cn * U                                   # end of the array in the sample
        n = int(g.size * depth / L)
        x = rng.integers(0, g.size - L + 1, n)
        reads = g[x[:, None] + np.arange(L)[None, :]]
        gcf = ((reads == 67) | (reads == 71)).mean(1)
        if gc_bias:
            keep = rng.random(n) < np.clip(1.0 - 2.5 * (gcf - 0.45), 0.3, 1.3) / 1.3
            x, reads = x[keep], reads[keep]
        n = x.size
        if error_rate:
            e = rng.random(reads.shape) < error_rate
            reads = reads.copy()
            reads[e] = _ACGT[(np.searchsorted(_ACGT, reads[e]) + rng.integers(1, 4, int(e.sum()))) % 4]
        qual = np.full(reads.shape, 40 + 33, np.uint8)
        if low_quality_share:
            lq = rng.random(reads.shape) < low_quality_share
            qual[lq] = rng.integers(2, 20, int(lq.sum())) + 33
        dup = rng.random(n) < duplicate_share
        recs = []
        for i in range(n):
            xi = int(x[i])
            cig, mq = ((("M", L),), 60)
            if xi + L <= A0:
                pos = xi
            elif xi >= S1:
                pos = xi - (cn - R) * U
            elif cn == 0:                                 # spans the empty site: split read, larger part kept
                a = A0 - xi
                if a >= L - a:
                    pos, cig = xi, (("M", a), ("S", L - a))
                else:
                    pos, cig = A0 + R * U, (("S", a), ("M", L - a))
            elif xi < A0:                                 # left edge: anchored by the flank
                pos = xi
                if R == 0:
                    a = A0 - xi
                    cig = (("M", a), ("S", L - a))
            elif xi + L > S1:                             # right edge: anchored by the flank
                pos = xi - (cn - R) * U
            else:
                o = (xi - A0) % U
                if o + L <= U:
                    r = int(rng.integers(0, R))
                    pos, mq = A0 + r * U + o, (60 if R == 1 else 0)
                elif R >= 2:
                    r = int(rng.integers(0, R - 1))
                    pos, mq = A0 + r * U + o, (60 if R == 2 else 0)
                else:
                    a = U - o
                    if a >= L - a:
                        pos, cig = A0 + o, (("M", a), ("S", L - a))
                    else:
                        pos, cig = A0, (("S", a), ("M", L - a))
            fl = 0x400 if dup[i] else 0
            recs.append(RecText((fl, self.contig, int(pos), mq, cig, reads[i].tobytes(),
                                 qual[i].tobytes() if with_quality else None, b"r%d" % i)))
        return recs


def context_gc_class(seq, pos, k, flank=60, classes=None):
    """GC class of the fragment [pos - flank, pos + k + flank) around each word, scaled to 0..k (so that it can be
    given to the normalisation in place of the word's own GC count)."""
    classes = k if classes is None else classes
    gc = np.concatenate([[0], np.cumsum((seq == 67) | (seq == 71))])
    pos = np.asarray(pos, np.int64)
    a = np.clip(pos - flank, 0, seq.size)
    b = np.clip(pos + k + flank, 0, seq.size)
    return np.round((gc[b] - gc[a]) / np.maximum(b - a, 1) * classes).astype(np.int64)


def unmapped(rec):
    """The same read as an unplaced record (flag 4, '*')."""
    return RecText((rec[0] | 0x4, "*", -1, 0, (), rec[5], rec[6], rec[7]))


def moved(rec, contig, pos0):
    """The same read placed elsewhere (a mis-placed read), MAPQ 0."""
    return RecText((rec[0], contig, int(pos0), 0, (("M", len(rec[5])),), rec[5], rec[6], rec[7]))
