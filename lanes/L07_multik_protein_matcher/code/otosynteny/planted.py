"""Synthetic fixture: two planted genomes with a known answer (no project data).

Genome A, chromosome a1: 60 genes g00..g59 (1 kb genes every 10 kb), strands in a fixed pattern, plus three
tandem genes without partner (orthogroup OGT) between g50 and g51. Chromosome a2: 30 genes h00..h29.
Chromosome a3: 9 genes, only u04 has a partner (its neighbours have none).
Genome B:
  b1 = partners of g00..g19 in the same order and strand                      (collinear block)
     + partners of g39..g20, order reversed and strands flipped               (inverted block)
     + partners of g40..g59 in the same order, WITHOUT the partner of g45     (collinear block)
       with two tandem genes without partner (OGT) between the partners of g50 and g51
  b2 = partners of h00..h29 in order, with the partner of g45 inserted after h14   (translocated gene)
  b3 = 9 genes, only the partner of u04 has a partner
Assembly gap in A between g10 and g11. Excluded interval in A covering g54..g56.
"""
from .core import Genome


def build():
    A, B, pairs = [], [], []

    def strand(i):
        return "-" if i % 3 == 0 else "+"

    def flip(s):
        return "+" if s == "-" else "-"

    # ---- genome A
    pos = 0
    for i in range(60):
        pos += 10000
        A.append(dict(id="g%02d" % i, chrom="a1", start=pos, end=pos + 999, strand=strand(i), og="OG_g%02d" % i))
        if i == 50:
            for t in range(3):
                pos += 2000
                A.append(dict(id="gT%d" % t, chrom="a1", start=pos, end=pos + 999, strand="+", og="OGT"))
    for i in range(30):
        A.append(dict(id="h%02d" % i, chrom="a2", start=10000 * (i + 1), end=10000 * (i + 1) + 999, strand=strand(i), og="OG_h%02d" % i))
    for i in range(9):
        A.append(dict(id="u%02d" % i, chrom="a3", start=10000 * (i + 1), end=10000 * (i + 1) + 999, strand="+", og="OG_u%02d" % i))
    # ---- genome B
    order = [("g%02d" % i, False) for i in range(20)] + [("g%02d" % i, True) for i in range(39, 19, -1)] + \
            [("g%02d" % i, False) for i in range(40, 60) if i != 45]
    pos = 0
    for gid, inv in order:
        pos += 10000
        i = int(gid[1:])
        B.append(dict(id="B" + gid, chrom="b1", start=pos, end=pos + 999, strand=flip(strand(i)) if inv else strand(i), og="OG_" + gid))
        pairs.append((gid, "B" + gid))
        if gid == "g50":
            for t in range(2):
                pos += 2000
                B.append(dict(id="BgT%d" % t, chrom="b1", start=pos, end=pos + 999, strand="+", og="OGT"))
    pos = 0
    for i in range(30):
        pos += 10000
        B.append(dict(id="Bh%02d" % i, chrom="b2", start=pos, end=pos + 999, strand=strand(i), og="OG_h%02d" % i))
        pairs.append(("h%02d" % i, "Bh%02d" % i))
        if i == 14:
            pos += 10000
            B.append(dict(id="Bg45", chrom="b2", start=pos, end=pos + 999, strand=strand(45), og="OG_g45"))
            pairs.append(("g45", "Bg45"))
    for i in range(9):
        B.append(dict(id="Bu%02d" % i, chrom="b3", start=10000 * (i + 1), end=10000 * (i + 1) + 999, strand="+", og="OG_v%02d" % i))
    pairs.append(("u04", "Bu04"))
    pairs.sort()
    gaps_a = {"a1": [(111500, 112500)]}            # between g10 (ends 110999) and g11 (starts 120000)
    excl_a = {"a1": [(555000, 580000)]}            # holds g54, g55 and g56 (the three tandem genes shift later coordinates by 6 kb)
    return dict(A=Genome(A), B=Genome(B), pairs=pairs, gaps_a=gaps_a, excl_a=excl_a)
