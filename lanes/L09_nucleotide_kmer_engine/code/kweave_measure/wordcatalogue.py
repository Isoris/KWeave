"""Catalogue of marker words in genes: where they lie in the gene and how specific they are (port of the ED9 lane of 28 Dec 2026).

Level of a word = the finest group that holds EVERY genomic position of the word, in all genomes given: one copy, then the declared groups in
their order, else not specific. A position counts for a group when the whole word lies in the span (gene record + upstream) of a listed gene
of that group. One copy also needs that the word lies in the span of no other REPORTED gene; an overlapping gene that is not reported does not
take the level away, because the word still has one place in the genomes.
Junction words lie on the spliced sequence across an exon end. Found in a genome: not specific. Else their level comes from the genes whose
annotated transcripts carry them.
Sample: words whose hash falls into one of S equal parts. A word is in the sample or not, wherever it occurs, so its level is exact and only
the number of words is estimated (x S, 95 % interval)."""
from __future__ import annotations

import collections
import gzip
import time

import numpy as np

from nkmer import core

U64 = np.uint64
FEATURES = ["CDS", "UTR", "intron", "donor", "acceptor", "donor and acceptor", "upstream", "gene record outside the model", "junction"]
CDS, UTR, INTRON, DONOR, ACCEPTOR, BOTH, UPSTREAM, OUTSIDE, JUNCTION = range(9)
GROUPS = [("CDS", (CDS,)), ("UTR", (UTR,)), ("donor", (DONOR, BOTH)), ("acceptor", (ACCEPTOR, BOTH)), ("intron", (INTRON,)), ("upstream", (UPSTREAM,))]
EXONIC = (CDS, UTR, DONOR, ACCEPTOR, BOTH)
SEGMENTS = ["upstream", "first exon", "first intron", "inner exons", "inner introns", "last intron", "last exon", "donor", "acceptor", "junction"]
BINS = 10


# ------------------------------------------------------------------------------------------------ gene models
def merge(iv, gap):
    """sorted intervals; pieces closer than `gap` are one exon (frame corrections of a lift-over are not introns)"""
    iv = sorted(iv)
    out = [list(iv[0])]
    for s, e in iv[1:]:
        if s - out[-1][1] < gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [tuple(x) for x in out]


def read_gff(path):
    """GFF3 -> genes {id: (contig, start0, end, strand)}, transcripts {gene: [transcript]}, exons and cds {transcript: [(start0, end)]}"""
    genes, parent, ex, cd = {}, {}, collections.defaultdict(list), collections.defaultdict(list)
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("##FASTA"):
                break
            if line.startswith("#"):
                continue
            c = line.rstrip("\r\n").split("\t")
            if len(c) < 9:
                continue
            a = dict(x.strip().split("=", 1) for x in c[8].split(";") if "=" in x)
            if c[2] in ("exon", "CDS"):
                for p in a.get("Parent", "").split(","):
                    (ex if c[2] == "exon" else cd)[p].append((int(c[3]) - 1, int(c[4])))
            elif c[2] in ("gene", "pseudogene", "ncRNA_gene"):
                if not a.get("ID"):
                    raise ValueError(f"a {c[2]} row without ID: {c[0]} {c[3]}-{c[4]}")
                if a.get("ID") in genes:
                    raise ValueError(f"gene id twice in the GFF: {a['ID']}")
                genes[a["ID"]] = (c[0], int(c[3]) - 1, int(c[4]), c[6])
            elif "ID" in a and "Parent" in a:
                parent[a["ID"]] = a["Parent"]
    tx = collections.defaultdict(list)
    for t in {*ex, *cd}:
        g, up = t, set()
        while g is not None and g not in genes and g not in up:                # gene > primary transcript > miRNA > exon
            up.add(g)
            g = parent.get(g, "").split(",")[0] or None
        if g in genes:
            tx[g].append(t)
    return genes, tx, ex, cd


def choose_model(ts, ex, cd, gap, wanted=""):
    """-> (transcript, how, exons, cds): the declared transcript, else the one with the longest CDS"""
    if wanted:
        if wanted not in ts:
            raise ValueError(f"transcript {wanted} is not a transcript of its gene")
        t, how = wanted, "declared"
    elif ts:
        size = lambda v: sum(b - a for a, b in v)
        t = max([t for t in ts if t in cd] or ts, key=lambda t: (size(cd.get(t, [])), size(ex.get(t, [])), t))
        how = "longest CDS"
    else:
        return "", "no model", [], []
    return t, how, merge(ex.get(t) or cd[t], gap), merge(cd[t], gap) if t in cd else []


def upstream(gene, others, size, length):
    """interval of `size` bases before the gene, cut at the nearest other gene; `others` = arrays start0, end of the other genes of the contig"""
    _c, s, e, strand = gene
    S, E = others
    if strand != "-":
        near = E[(S < s) & (E > s - size)]
        return int(max([s - size, 0, *np.minimum(near, s)])), s
    near = S[(E > e) & (S < e + size)]
    return e, int(min([e + size, length, *np.maximum(near, e)]))


def features(start0, end, strand, exons, cds, up, lo, hi, k):
    """feature code and exon / intron number (direction of transcription) of every window that starts at lo .. hi - k"""
    n = int(hi - lo - k + 1)
    if n <= 0:
        return np.zeros(0, np.uint8), np.zeros(0, np.uint16)
    p = np.arange(lo, lo + n)
    q = p + k
    f, num = np.full(n, OUTSIDE, np.uint8), np.zeros(n, np.uint16)
    plus = strand != "-"
    if exons:
        ne = len(exons)
        S, E = np.array([x[0] for x in exons]), np.array([x[1] for x in exons])
        i, j = np.searchsorted(S, p, "right") - 1, np.searchsorted(S, q - 1, "right") - 1      # exon at or before the first / last base
        first, last = (i >= 0) & (p < E[np.maximum(i, 0)]), (j >= 0) & (q - 1 < E[np.maximum(j, 0)])
        inside = (p >= S[0]) & (q <= E[-1])
        exno = lambda x: x + 1 if plus else ne - x
        inno = lambda x: x + 1 if plus else ne - 1 - x
        m = first & last & (i == j)
        f[m], num[m] = UTR, exno(i)[m]
        for a, b in cds:                                                                       # one coding base makes an exon word a CDS word
            f[m & (p < b) & (q > a)] = CDS
        z = inside & ~m
        f[z], num[z] = BOTH, inno(np.maximum(i, 0))[z]
        for x, code in ((inside & ~first & ~last & (i == j), INTRON), (inside & first & ~last & (i == j), DONOR if plus else ACCEPTOR),
                        (inside & ~first & last & (j == i + 1), ACCEPTOR if plus else DONOR)):
            f[x], num[x] = code, inno(i)[x]
    if up[1] > up[0]:
        m = (q > up[0]) & (p < up[1])
        f[m], num[m] = UPSTREAM, 0
    return f, num


def junction_starts(exons, k):
    """window starts on the spliced sequence (genome order) that span at least one exon end, and the cumulative exon ends"""
    L = np.cumsum([b - a for a, b in exons])
    w = [np.arange(max(0, x - k + 1), min(x, L[-1] - k + 1)) for x in L[:-1]]
    return np.unique(np.concatenate(w)).astype(np.int64) if w else np.zeros(0, np.int64), L


# ------------------------------------------------------------------------------------------------ words
def in_sample(w, S):
    """True for the words of part 0 of S (S = 1, 2, 4 ...): the top bits of a multiplicative hash"""
    b = int(np.log2(S))
    if 2 ** b != S:
        raise ValueError("the sample must be 1 in 1, 2, 4, 8, 16 ...")
    return np.ones(len(w), bool) if b == 0 else ((w * core._HMUL) >> U64(64 - b)) == 0


def read(path, fai, contig, a, b, tries=7):
    """core.fetch; a failed or short read is tried again for about a minute (a long run must not end, or go on with missing bases, for one hiccup)"""
    want = max(0, min(fai[contig][0], int(b)) - max(0, int(a)))
    for i in range(tries):
        try:
            x = core.fetch(path, fai, contig, a, b)
            if len(x) == want:
                return x
            why = f"{len(x)} of {want} bases read"
        except OSError as e:
            why = e
        if i < tries - 1:
            print(f"reading {path} failed ({why}); trying again", flush=True)
            time.sleep(2 ** i)
    raise OSError(f"{path}, {contig}:{a}-{b}: {why}")


def count_genome(path, k, index, threads, log=None):
    """occurrences of every word of `index` in one genome, both strands"""
    n = len(index)
    cnt, buf, size = np.zeros(n, np.int64), [], 0
    chunk = 1 << 19
    fai = core.read_fai(path)
    for name in fai:
        seq = read(path, fai, name, 0, fai[name][0])
        L = len(seq)
        off = list(range(0, max(0, L - k + 1), chunk))
        for g in range(0, len(off), threads * 4):
            for _p, ci in core._map(lambda s: core._chunk_hits(core.encode(seq[s:s + chunk + k - 1]), k, index), off[g:g + threads * 4], threads):
                buf.append(ci)
                size += ci.size
            if size > 20_000_000:
                cnt += np.bincount(np.concatenate(buf), minlength=n)
                buf, size = [], 0
        if log and L > 5_000_000:
            log(f"scanned {name}")
    if buf:
        cnt += np.bincount(np.concatenate(buf), minlength=n)
    return cnt


def levels(word, locus, pos, N, groups, rival=None, blocks=8):
    """word, locus, pos: one row per word occurrence inside a listed gene span; N: occurrences of every word in all genomes;
    groups: list of integer labels per locus, the first = the locus itself; rival: True for the loci that can take `one copy` from another (default all).
    -> (level per row, number of genes that hold the word per row: the gene itself and its rivals).
    Level len(groups) = not specific."""
    lev, nc = np.full(len(word), len(groups), np.uint8), np.zeros(len(word), np.int32)
    rival = np.ones(len(groups[0]), bool) if rival is None else np.asarray(rival, bool)
    edge = np.linspace(0, len(N), blocks + 1).astype(np.int64)
    for a, b in zip(edge[:-1], edge[1:]):
        z = np.flatnonzero((word >= a) & (word < b))
        if not len(z):
            continue
        w = word[z].astype(np.int64) - a
        n = N[a:b][w]
        occ = np.unique((w.astype(U64) << U64(36)) | pos[z].astype(U64), return_inverse=True)[1].astype(np.int64)      # one id per word and position
        no = int(occ.max()) + 1
        for i in range(len(groups) - 1, -1, -1):
            g = groups[i]
            s = int(g.max()) + 1
            uk, inv = np.unique(w * s + g[locus[z]], return_inverse=True)
            npos = np.bincount(np.unique(inv.astype(np.int64) * no + occ) // no, minlength=len(uk))[inv]              # different positions of the word in the group
            if (npos > n).any():
                raise AssertionError("more positions in the genes than in the genomes: the FASTA and the scan disagree")
            ok = npos == n
            if i == 0:
                nc[z] = np.bincount(uk // s, weights=rival[uk % s], minlength=b - a).astype(np.int32)[w] + ~rival[locus[z]]     # group 0 = the locus index
                ok &= nc[z] == 1
            lev[z[ok]] = i
    return lev, nc


def junction_levels(word, gene, own, groups, in_genome):
    """word, gene: pairs (junction word, gene with a transcript that carries it), each once; own: the gene of every row to be labelled = (word, gene).
    -> (level per row of `own`, number of genes per word)"""
    ow, og = own
    n = len(in_genome)
    ngen = np.bincount(word, minlength=n)
    lev = np.full(len(ow), len(groups), np.uint8)
    for i in range(len(groups) - 1, -1, -1):
        g = groups[i]
        s = int(g.max()) + 1
        uk, ct = np.unique(word.astype(np.int64) * s + g[gene], return_counts=True)
        lev[(ct[np.searchsorted(uk, ow.astype(np.int64) * s + g[og])] == ngen[ow]) & ~in_genome[ow]] = i
    return lev, ngen


def interval(x, n, S):
    """x of n sampled words -> 95 % interval of the number of words and of the share"""
    from scipy.stats import beta, nbinom
    lo, hi = (x + int(nbinom.ppf(.025, x, 1 / S)) if x else 0), x + int(nbinom.ppf(.975, x + 1, 1 / S))      # every word is in the sample with chance 1 / S
    return lo, hi, (float(beta.ppf(.025, x, n - x + 1)) if x else 0.0), (float(beta.ppf(.975, x + 1, n - x)) if x < n else 1.0)


# ------------------------------------------------------------------------------------------------ the run
class Catalogue:
    """genomes {name: FASTA path (indexed)}; loci: list of dicts genome, contig, start0, end, strand, exons, cds, up, set, gene (index into the
    genes of the annotation); groups: arrays per locus (first = the locus)."""

    def __init__(self, genomes, loci, groups, k, sample, exact_sets, exact_codes, map_loci=(), threads=4, log=print, seed=1, n_neg=1000):
        self.G, self.L, self.groups, self.k, self.S, self.log, self.threads = genomes, loci, groups, k, sample, log, threads
        self.names = list(genomes)
        self.fai = {h: core.read_fai(p) for h, p in genomes.items()}
        off, x = {}, 0
        for h in self.names:
            for c, v in self.fai[h].items():
                off[(h, c)] = x
                x += v[0]
        if x >= 1 << 36:
            raise ValueError("more than 68 Gb of sequence")
        self.lo = np.array([min(r["start0"], r["up"][0]) if r["up"][1] > r["up"][0] else r["start0"] for r in loci], np.int64)
        self.hi = np.array([max(r["end"], r["up"][1]) if r["up"][1] > r["up"][0] else r["end"] for r in loci], np.int64)
        reported = np.array([bool(r["set"]) for r in loci])
        exact = np.array([bool(r["set"]) and (sample == 1 or r["set"] in exact_sets) for r in loci])
        mapped = np.zeros(len(loci), bool)
        mapped[list(map_loci)] = True
        ec = np.zeros(9, bool)
        ec[list(range(8)) if sample == 1 else list(exact_codes)] = True
        self.mapped, self.exact_codes, self.reported, self.counted = mapped, ec, reported, exact & ec.any()
        self.readable = np.zeros(len(loci), np.int64)                          # words without N inside the gene
        # the words to count
        T = []
        self.jrow = self._own_junctions(reported)
        for i in np.flatnonzero(reported | mapped):
            w, ok = self.words(i)
            f = self.label(i)[0]
            z = self.lo[i] + np.arange(len(w))
            self.readable[i] = (ok & (z >= loci[i]["start0"]) & (z + k <= loci[i]["end"])).sum()
            keep = mapped[i] | (exact[i] & ec[f]) | (reported[i] & in_sample(w, sample) if sample > 1 else False)
            T.append(np.unique(w[ok & keep]))
        rng = np.random.default_rng(seed)
        neg = np.unique(core.canonical_int(rng.integers(0, 1 << 62, n_neg, dtype=U64) >> U64(max(0, 62 - 2 * k)), k))
        self.index = core.KmerIndex(np.concatenate([*T, self.jrow["w"], neg]))
        T = None
        log(f"{len(self.index):,} different words to count")
        # where they lie in the listed genes
        R = [[], [], [], [], [], []]
        for i in range(len(loci)):
            w, ok = self.words(i)
            if not len(w):
                continue
            z, p = self.index.lookup(w)
            z, p = z[ok[z]], p[ok[z]]
            f, num = self.label(i)
            for a, v in zip(R, (p.astype(np.int32), np.full(len(z), i, np.int32), z.astype(np.int32), f[z], num[z],
                                (exact[i] & ec[f[z]]) | ((reported[i] & in_sample(w[z], sample)).astype(np.uint8) << 1).astype(np.uint8) if sample > 1
                                else np.full(len(z), 3 if exact[i] else 0, np.uint8))):
                a.append(v)
        self.word, self.locus, self.at, self.feat, self.num, use = [np.concatenate(a) for a in R]
        R = None
        self.is_exact, self.is_sample = (use & 1) > 0, (use & 2) > 0
        base = np.array([off[(r["genome"], r["contig"])] for r in loci], np.int64) + self.lo
        log(f"{len(self.word):,} positions of these words in the listed genes")
        self.cnt = {}
        for h in self.names:
            self.cnt[h] = count_genome(genomes[h], k, self.index, threads)
            log(f"counted in {h}")
        self.N = sum(self.cnt.values())
        self.neg_found, self.neg_n = int((self.N[np.searchsorted(self.index.kmers, neg)] > 0).sum()), len(neg)
        self.level, self.ncopies = levels(self.word, self.locus, base[self.locus] + self.at, self.N, groups, reported)
        self.word_level = np.full(len(self.index), len(groups), np.uint8)
        np.minimum.at(self.word_level, self.word, self.level)                  # one level per word, the finest one, also where genes overlap
        log("levels done")

    def fetch(self, i, a, b):
        r = self.L[i]
        return core.encode(read(self.G[r["genome"]], self.fai[r["genome"]], r["contig"], a, b))

    def words(self, i):
        return core.canonical_kmers(self.fetch(i, self.lo[i], self.hi[i]), self.k)

    def label(self, i):
        r = self.L[i]
        return features(r["start0"], r["end"], r["strand"], r["exons"], r["cds"], r["up"], int(self.lo[i]), int(self.hi[i]), self.k)

    def spliced(self, genome, contig, exons):
        c = np.concatenate([core.encode(read(self.G[genome], self.fai[genome], contig, a, b)) for a, b in exons])
        s, L = junction_starts(exons, self.k)
        w, ok = core.canonical_kmers(c, self.k)
        s = s[ok[s]] if len(s) else s
        return w[s], s, L

    def _own_junctions(self, reported):
        O = dict(w=[], locus=[], at=[], num=[])
        for i in np.flatnonzero(reported):
            r = self.L[i]
            e = r["exons"]
            if len(e) < 2:
                continue
            w, s, L = self.spliced(r["genome"], r["contig"], e)
            j = np.searchsorted(L, s, "right")
            O["w"].append(w)
            O["locus"].append(np.full(len(w), i, np.int32))
            O["at"].append(np.array([a for a, _b in e])[j] + s - np.r_[0, L][j])
            O["num"].append(np.where(r["strand"] != "-", j + 1, len(e) - 1 - j))
        e = {"w": np.zeros(0, U64)}
        return {k: np.concatenate(v) if v else e.get(k, np.zeros(0, np.int64)) for k, v in O.items()}

    def junctions(self, transcripts, gene_groups, gene_genome):
        """transcripts: iterable of (gene index, genome, contig, exons) of the whole annotation; gene_groups: labels per gene; the genes of the
        listed loci are r['gene']"""
        J = self.jrow
        u, inv = np.unique(J["w"], return_inverse=True)
        ix = core.KmerIndex(u) if len(u) else None
        P = [np.stack([inv, np.array([r["gene"] for r in self.L], np.int64)[J["locus"]]], 1)] if len(u) else []
        n = 0
        for g, h, c, e in transcripts:
            if len(e) < 2 or ix is None:
                continue
            w, _s, _L = self.spliced(h, c, e)
            _z, p = ix.lookup(w)
            n += 1
            if len(p):
                p = np.unique(p)
                P.append(np.stack([p, np.full(len(p), g)], 1))
        self.n_transcripts = n
        H = np.unique(np.concatenate(P), axis=0) if P else np.zeros((0, 2), np.int64)
        self.j_in_genome = self.N[np.searchsorted(self.index.kmers, u)] > 0
        J["word"] = inv.astype(np.int64)
        J["level"], self.j_genes = junction_levels(H[:, 0], H[:, 1], (inv, np.array([r["gene"] for r in self.L], np.int64)[J["locus"]]), gene_groups, self.j_in_genome)
        self.j_level = np.full(len(u), len(gene_groups), np.uint8)
        np.minimum.at(self.j_level, inv, J["level"])
        self.j_by_genome = {h: np.bincount(H[gene_genome[H[:, 1]] == i, 0], minlength=len(u)) for i, h in enumerate(self.names)}
        self.log(f"junction words compared with {n:,} spliced transcripts")
