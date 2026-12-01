"""Deterministic synthetic fixture (seed 20261129). Nothing here is a biological result.

Reference: two contigs (~0.1 Mb) of random sequence with planted elements:
  family A (repeat_unit, 240 bp): subfamily A1 = A1_c1, A1_c2 (identical), A1_c3 (2 substitutions), A1_c4 (identical
      to c1, planted reverse-complemented); subfamily A2 = A2_c1, A2_c2 (identical), A2_c3 (1 substitution); A2 differs
      from A1 in a 40-bp block
  family H (repeat_unit, 240 bp, 75 % GC, GC-rich flanks): H_c1..H_c3 identical            (GC normalisation test)
  family G (gene, 1,200 bp): G1 (holds one N and one IUPAC R), G2 (substitution every 150 bp, a SINE inside),
      G3 (substitution every 20 bp: shares no 31-mer with G1); a 150-bp fragment of G1 planted elsewhere, unannotated
      = off-target
  family SD1 (sd_block, 1,500 bp): SD1_a, SD1_b (substitution every 100 bp); a divergent SINE inside (exclusion FASTA
      only); the first 200 bp of SD1_b are in the exclusion BED; a 120-bp stretch shared with G3 (SHARED markers:
      3 occurrences per haploid genome in POS-1x, 2 in POS-spike)
  controls (SINGLE_COPY): 20 at 50 % GC, 10 at 75 % GC, 10 at 30 % GC; NEG-CTRL_dup = a control planted twice
  NEG-absent_sequence (not in the reference); JUNC_A2_tandem_hypothetical (hypothetical tandem junction, K5-like)
Samples (reads simulated without errors, 150 bp, both strands, 40x per homologue):
  POS-1x      two homologues = the reference
  POS-spike   A2 units 5.5 per haploid genome (3 + 4 on one homologue, 3 + 1 on the other; one tandem junction),
              H units 4.5, G2 deleted on one homologue (0.5), G3 deleted on both (0)
  POS-gcbias  the reference, reads thinned by read GC (keep probability 1 - 3 x (GC - 0.5), between 0.25 and 1)
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import core
from .targets import Target, TargetSet, CONTROL_CLASS, NEGATIVE_CLASS

SEED = 20261129
READ_LEN = 150
DEPTH_PER_HOMOLOGUE = 40
# stated tolerances of the synthetic recovery tests (fixture only; not a claim about real reads)
DOSAGE_REL_TOL = 0.15      # group dosage, relative
COPY_ABS_TOL = 0.25        # copy value on the 0 / 0.5 / 1 scale, absolute (one or two short tracts: coverage noise)
GC_REL_TOL = 0.20          # GC-biased sample, GC-matched normalisation, relative

_NEXT = str.maketrans("ACGT", "CGTA")


def _mutate(seq, positions):
    s = list(seq)
    for p in positions:
        s[p] = s[p].translate(_NEXT)
    return "".join(s)


class _Contig:
    def __init__(self, name):
        self.name, self.parts, self.n, self.coords = name, [], 0, {}

    def add(self, seq, label=None):
        s = self.n
        self.parts.append(seq)
        self.n += len(seq)
        if label:
            self.coords[label] = (s, self.n)
        return s

    def seq(self):
        return "".join(self.parts)


class Fixture:
    pass


def build_fixture(outdir=None) -> Fixture:
    rng = np.random.default_rng(SEED)

    def rnd(n, gc=0.5):
        return "".join(np.array(list("ACGT"))[rng.choice(4, size=n, p=[(1 - gc) / 2, gc / 2, gc / 2, (1 - gc) / 2])])

    A1 = rnd(240)
    A2 = A1[:100] + A1[100:140].translate(_NEXT) + A1[140:]
    A1m, A2m = _mutate(A1, [60, 180]), _mutate(A2, [30])
    H = rnd(240, 0.75)
    G = rnd(1200)
    SINE, SINE_div = rnd(180), rnd(180)
    G1ref = G[:300] + "N" + G[301:310] + "R" + G[311:]
    G2 = _mutate(G, range(75, 1200, 150))
    G2 = G2[:900] + SINE + G2[1080:]
    G3 = _mutate(G, range(10, 1200, 20))
    x = rnd(1500)
    SH = rnd(120)                                   # a stretch shared by family G (G3) and family SD1: SHARED markers
    G3 = G3[:1000] + SH + G3[1120:]
    SDa = x[:700] + SINE_div + x[880:1200] + SH + x[1320:]
    SDb = _mutate(SDa, range(50, 1500, 100))

    c1, c2 = _Contig("fixLG01"), _Contig("fixLG02")
    c1.add(rnd(3000))
    for name, seq in (("A1_c1", A1), ("A1_c2", A1), ("A1_c3", A1m), ("A1_c4", core.revcomp(A1)),
                      ("A2_c1", A2), ("A2_c2", A2), ("A2_c3", A2m)):
        c1.add(seq, name)
        c1.add(rnd(1500))
    c1.add(G1ref, "G1"); c1.add(rnd(1500))
    c1.add(G2, "G2"); c1.add(rnd(1500))
    c1.add(SDa, "SD1_a"); c1.add(rnd(1500))
    c1.add(SINE); c1.add(rnd(1500))
    for i in range(20):
        c1.add(rnd(500)); c1.add(rnd(400), f"CTRL_mid_{i:02d}"); c1.add(rnd(500))
    c1.add(rnd(3000))

    c2.add(rnd(3000))
    c2.add(G3, "G3"); c2.add(rnd(1500))
    c2.add(G[500:650], "_offtarget_G1_fragment"); c2.add(rnd(1500))
    c2.add(SDb, "SD1_b"); c2.add(rnd(1500))
    c2.add(SINE); c2.add(rnd(1500)); c2.add(SINE); c2.add(rnd(1500))
    for i in range(3):
        c2.add(rnd(300, 0.75)); c2.add(H, f"H_c{i + 1}"); c2.add(rnd(300, 0.75)); c2.add(rnd(1500))
    for tag, gc in (("gc", 0.75), ("at", 0.30)):
        for i in range(10):
            blk = rnd(1000, gc)
            c2.add(blk[:300]); c2.add(blk[300:700], f"CTRL_{tag}_{i:02d}"); c2.add(blk[700:]); c2.add(rnd(500))
    dup = rnd(400)
    c2.add(dup, "NEG-CTRL_dup"); c2.add(rnd(1500)); c2.add(dup); c2.add(rnd(3000))
    neg_absent = rnd(600)
    junction = A2[-30:] + A2[:30]

    lev = {
        "A1_c1": ("A", "A1", "A_loc1"), "A1_c2": ("A", "A1", "A_loc1"), "A1_c3": ("A", "A1", "A_loc2"),
        "A1_c4": ("A", "A1", "A_loc2"), "A2_c1": ("A", "A2", "A_loc3"), "A2_c2": ("A", "A2", "A_loc3"),
        "A2_c3": ("A", "A2", "A_loc3"), "G1": ("G", "G_s1", "G_L1"), "G2": ("G", "G_s1", "G_L1"),
        "G3": ("G", "G_s2", "G_L2"), "SD1_a": ("SD1", "SD1", "SD1_a_loc"), "SD1_b": ("SD1", "SD1", "SD1_b_loc"),
        "H_c1": ("H", "H", "H_arr"), "H_c2": ("H", "H", "H_arr"), "H_c3": ("H", "H", "H_arr"),
    }
    typ = {"A": ("repeat_unit", "FIX_A_UNIT"), "H": ("repeat_unit", "FIX_H_UNIT"), "G": ("gene", "FIX_GENE_G"),
           "SD1": ("sd_block", "FIX_SD1")}
    targets = []
    seqs = {c.name: c.seq() for c in (c1, c2)}
    for c in (c1, c2):
        for label, (s, e) in c.coords.items():
            if label.startswith("_"):
                continue
            if label in lev:
                fam, sub, loc = lev[label]
                tt, tc = typ[fam]
                lv = (("family", fam), ("subfamily", sub), ("locus", loc), ("copy", label))
                strand = "-" if label == "A1_c4" else "+"
            else:
                tt, tc, lv, strand = "control", CONTROL_CLASS, (), "+"
            targets.append(Target(label, tt, tc, seqs[c.name][s:e], c.name, s, e, strand, lv))
    targets.append(Target("NEG-absent_sequence", "negative", NEGATIVE_CLASS, neg_absent,
                          note="NEG- control: not in the reference and not in any sample"))
    targets.append(Target("JUNC_A2_tandem_hypothetical", "junction", "FIX_JUNCTION", junction, hypothetical=True,
                          k_role="K5", note="hypothetical head-to-tail junction of two A2 units"))
    tset = TargetSet(targets)

    fx = Fixture()
    fx.contigs = seqs
    fx.coords = {**{k: ("fixLG01",) + v for k, v in c1.coords.items()}, **{k: ("fixLG02",) + v for k, v in c2.coords.items()}}
    fx.targets = tset
    fx.exclusion_seqs = {"SINE_fix": SINE, "SINE_div_fix": SINE_div}
    s_b = c2.coords["SD1_b"][0]
    fx.exclusion_bed = [("fixLG02", s_b, s_b + 200, "NEG-masked_interval")]
    fx.elements = dict(A1=A1, A2=A2, H=H, G=G, G1ref=G1ref, G2=G2, G3=G3, SINE=SINE, SINE_div=SINE_div, SDa=SDa, SDb=SDb)

    clean = lambda s: "".join(ch if ch in "ACGT" else "A" for ch in s)
    b1, b2 = clean(seqs["fixLG01"]), clean(seqs["fixLG02"])
    cut = lambda s, iv: s[:iv[0]] + s[iv[1]:]
    extra_a = (rnd(1000) + A2 + rnd(800) + A2 + rnd(800) + A2 + A2 + rnd(1000)
               + "".join(rnd(300, 0.75) + H + rnd(300, 0.75) + rnd(800) for _ in range(3)) + rnd(500))
    extra_b = rnd(1000) + A2 + rnd(1000)
    g2, g3 = c1.coords["G2"], c2.coords["G3"]
    fx.samples = {
        "POS-1x": dict(haps=[[b1, b2], [b1, b2]], gc_bias=False, seed=SEED + 1),
        "POS-spike": dict(haps=[[cut(b1, g2), cut(b2, g3), extra_a], [b1, cut(b2, g3), extra_b]], gc_bias=False, seed=SEED + 2),
        "POS-gcbias": dict(haps=[[b1, b2], [b1, b2]], gc_bias=True, seed=SEED + 3),
    }
    # expected dosage, mean copies per haploid genome (subfamily / family rows) or copy value (copy rows)
    fx.truth = {
        "POS-1x": {("subfamily", "A1"): 4, ("subfamily", "A2"): 3, ("family", "A"): 7, ("family", "H"): 3,
                   ("subfamily", "G_s1"): 2, ("family", "SD1"): 2, ("copy", "G2"): 1, ("copy", "G3"): 1,
                   ("copy", "A1_c3"): 1, ("copy", "JUNC_A2_tandem_hypothetical"): 0, ("copy", "NEG-absent_sequence"): 0,
                   ("shared", "FIX_GENE_G|FIX_SD1"): 3},
        "POS-spike": {("subfamily", "A1"): 4, ("subfamily", "A2"): 5.5, ("family", "A"): 9.5, ("family", "H"): 4.5,
                      ("subfamily", "G_s1"): 1.5, ("family", "SD1"): 2, ("copy", "G2"): 0.5, ("copy", "G3"): 0,
                      ("copy", "A1_c3"): 1, ("copy", "JUNC_A2_tandem_hypothetical"): 0.5, ("copy", "NEG-absent_sequence"): 0,
                      ("shared", "FIX_GENE_G|FIX_SD1"): 2},
        "POS-gcbias": {("family", "H"): 3},
    }
    fx.outdir = None
    if outdir:
        write_fixture(fx, outdir)
    return fx


def write_fixture(fx, outdir):
    os.makedirs(outdir, exist_ok=True)
    ref = os.path.join(outdir, "fixture_reference.fa")
    off, fai = 0, []
    with open(ref, "w", newline="\n") as fh:
        for name, seq in fx.contigs.items():
            head = f">{name}\n"
            fh.write(head)
            off += len(head)
            fai.append(f"{name}\t{len(seq)}\t{off}\t60\t61\n")
            for i in range(0, len(seq), 60):
                fh.write(seq[i:i + 60] + "\n")
            off += len(seq) + (len(seq) + 59) // 60
    with open(ref + ".fai", "w", newline="\n") as fh:
        fh.writelines(fai)
    fx.reference = ref
    fx.targets_tsv = os.path.join(outdir, "fixture_targets.tsv")
    fx.targets_fasta = os.path.join(outdir, "fixture_targets_sequences.fa")
    fx.targets.to_tsv(fx.targets_tsv, fx.targets_fasta)
    fx.exclude_fasta = os.path.join(outdir, "fixture_exclusion_SINE.fa")
    with open(fx.exclude_fasta, "w", newline="\n") as fh:
        for n, s in fx.exclusion_seqs.items():
            fh.write(f">{n}\n{s}\n")
    fx.exclude_bed = os.path.join(outdir, "fixture_exclusion.bed")
    with open(fx.exclude_bed, "w", newline="\n") as fh:
        for c, s, e, n in fx.exclusion_bed:
            fh.write(f"{c}\t{s}\t{e}\t{n}\n")
    with open(os.path.join(outdir, "fixture_truth.json"), "w") as fh:
        json.dump({s: {f"{lv}:{g}": v for (lv, g), v in t.items()} for s, t in fx.truth.items()}, fh, indent=1)
    fx.outdir = outdir
    return fx


def simulate_reads(fx, sample, depth=DEPTH_PER_HOMOLOGUE, read_len=READ_LEN, error_rate=0.0, with_quality=False):
    """Reads of one fixture sample, uniform starts, random strand; deterministic for a sample and its arguments.

    error_rate    substitution probability per base (the pilots simulated 0.2-0.5 %); 0 = error-free.
    with_quality  yield (sequence, Phred list): an erroneous base gets Q8 in 90 % of cases (else Q38), a correct
                  base Q38 (1 % of them Q8), so a base-quality filter removes most errors and few good bases."""
    spec = fx.samples[sample]
    rng = np.random.default_rng(spec["seed"])
    erng = np.random.default_rng(spec["seed"] + 7919)
    acgt = np.frombuffer(b"ACGT", np.uint8)
    for hap in spec["haps"]:
        for seq in hap:
            L = len(seq)
            n = int(round(depth * L / read_len))
            starts = rng.integers(0, L - read_len + 1, n)
            rev = rng.random(n) < 0.5
            keep = np.ones(n, bool)
            if spec["gc_bias"]:
                b = np.frombuffer(seq.encode(), np.uint8)
                cs = np.concatenate([[0], np.cumsum((b == 67) | (b == 71))])
                frac = (cs[starts + read_len] - cs[starts]) / read_len
                keep = rng.random(n) < np.clip(1.0 - 3.0 * (frac - 0.5), 0.25, 1.0)
            for s, r, k_ in zip(starts.tolist(), rev.tolist(), keep.tolist()):
                if not k_:
                    continue
                read = seq[s:s + read_len]
                if r:
                    read = core.revcomp(read)
                if error_rate or with_quality:
                    a = np.frombuffer(read.encode(), np.uint8).copy()
                    err = erng.random(read_len) < error_rate
                    if err.any():
                        idx = np.flatnonzero(err)
                        a[idx] = acgt[(core._LUT[a[idx]] + erng.integers(1, 4, idx.size)) % 4]
                    read = a.tobytes().decode()
                    if with_quality:
                        q = np.where(erng.random(read_len) < 0.01, 8, 38)
                        q[err] = np.where(erng.random(int(err.sum())) < 0.9, 8, 38)
                        yield read, q.tolist()
                        continue
                yield read


def add_variant_sample(fx):
    """Sample POS-variant: both homologues = the reference with planted variants in marker positions:
      a substitution at unit position 80 of every copy of family A (removes one of the 3 family-core tracts);
      a 1-bp deletion at position 230 of G2 (removes one copy-specific tract of G2);
      SD1_b replaced by the sequence of SD1_a (a divergent allele of a present copy: its assembled sequence is gone)."""
    b = {c: "".join(ch if ch in "ACGT" else "A" for ch in s) for c, s in fx.contigs.items()}
    edits = []
    for name in ("A1_c1", "A1_c2", "A1_c3", "A2_c1", "A2_c2", "A2_c3"):
        c, s, _e = fx.coords[name]
        edits.append((c, s + 80, s + 81, b[c][s + 80].translate(_NEXT)))
    c, s, e = fx.coords["A1_c4"]                       # reverse-complemented copy: the same unit position from its end
    edits.append((c, e - 81, e - 80, b[c][e - 81].translate(_NEXT)))
    c, s, _e = fx.coords["G2"]
    edits.append((c, s + 230, s + 231, ""))
    c, s, e = fx.coords["SD1_b"]
    ca, sa, ea = fx.coords["SD1_a"]
    edits.append((c, s, e, b[ca][sa:ea]))
    for c, s, e, rep in sorted(edits, key=lambda x: -x[1]):
        b[c] = b[c][:s] + rep + b[c][e:]
    hap = [b["fixLG01"], b["fixLG02"]]
    fx.samples["POS-variant"] = dict(haps=[hap, hap], gc_bias=False, seed=SEED + 4)
    fx.truth["POS-variant"] = {("family", "A"): 7, ("subfamily", "A1"): 4, ("subfamily", "A2"): 3, ("copy", "G2"): 1,
                               ("copy", "G1"): 1, ("copy", "SD1_a"): 2, ("copy", "SD1_b"): 0}
    return fx


def build_haplotype_fixture(outdir):
    """Two-haplotype reference (contigs hapA_c1, hapB_c1) for the combined-reference screen.

    Family X: XA1, XA2 (identical) on haplotype A, XB1 on haplotype B. The A copies carry a variant block at
    200-240, the B copy at 400-440. So there are words shared by both haplotypes, A-only words and B-only words.
    Unannotated fragments: XA[190:260] planted on haplotype B (cross-haplotype off-target of A-only words) and
    XA[380:460] planted on haplotype A (own-haplotype off-target). Controls: 6 per haplotype, plus CTRL_both whose
    sequence is also present, unannotated, on the other haplotype."""
    rng = np.random.default_rng(SEED + 100)

    def rnd(n):
        return "".join(np.array(list("ACGT"))[rng.integers(0, 4, n)])

    X = rnd(600)
    XA = X[:200] + X[200:240].translate(_NEXT) + X[240:]
    XB = X[:400] + X[400:440].translate(_NEXT) + X[440:]
    a, bq = _Contig("hapA_c1"), _Contig("hapB_c1")
    a.add(rnd(2000)); a.add(XA, "XA1"); a.add(rnd(1500)); a.add(XA, "XA2"); a.add(rnd(1500))
    a.add(XA[380:460], "_own_offtarget"); a.add(rnd(1500))
    bq.add(rnd(2000)); bq.add(XB, "XB1"); bq.add(rnd(1500)); bq.add(XA[190:260], "_cross_offtarget"); bq.add(rnd(1500))
    both = rnd(300)
    for i in range(6):
        a.add(rnd(300), f"CTRL_A_{i}"); a.add(rnd(500))
        bq.add(rnd(300), f"CTRL_B_{i}"); bq.add(rnd(500))
    a.add(both, "CTRL_both"); a.add(rnd(1000))
    bq.add(both, "_ctrl_both_copy"); bq.add(rnd(1000))
    seqs = {c.name: c.seq() for c in (a, bq)}
    targets = []
    for c in (a, bq):
        for label, (s, e) in c.coords.items():
            if label.startswith("_"):
                continue
            if label.startswith("X"):
                sub = "X_A" if label.startswith("XA") else "X_B"
                targets.append(Target(label, "repeat_unit", "FIX_X", seqs[c.name][s:e], c.name, s, e, "+",
                                      (("family", "X"), ("subfamily", sub), ("locus", sub + "_loc"), ("copy", label))))
            else:
                targets.append(Target(label, "control", CONTROL_CLASS, seqs[c.name][s:e], c.name, s, e))
    fx = Fixture()
    fx.contigs, fx.targets = seqs, TargetSet(targets)
    fx.coords = {**{k: ("hapA_c1",) + v for k, v in a.coords.items()}, **{k: ("hapB_c1",) + v for k, v in bq.coords.items()}}
    fx.elements = dict(X=X, XA=XA, XB=XB)
    fx.haplotypes = {"hapA": "hapA_", "hapB": "hapB_"}
    fx.exclusion_seqs, fx.exclusion_bed, fx.truth, fx.samples = {}, [], {}, {}
    write_fixture(fx, outdir)
    return fx


def write_reads_fastq(fx, sample, path):
    import gzip
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "wt", newline="\n") as fh:
        for i, r in enumerate(simulate_reads(fx, sample)):
            fh.write(f"@{sample}_{i}\n{r}\n+\n{'I' * len(r)}\n")
    return path
