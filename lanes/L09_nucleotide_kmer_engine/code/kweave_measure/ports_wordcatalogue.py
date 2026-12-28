"""`measure word-catalogue`: marker words of genes by place in the gene and by level. `measure word-catalogue-page`: the page of its tables."""
from __future__ import annotations

import gzip
import json
import os
import sys
import time

import numpy as np
import pandas as pd

from nkmer import core

from . import ports, wordcatalogue as W
from .ports_lowcall import _need, _tsv
from .runrecord import Run

EXPERIMENTAL = "[EXPERIMENTAL]"
FILES = ["WORDS_BY_PLACE.tsv", "COPIES.tsv", "PROFILE.tsv", "MAP.tsv", "CHECKS.tsv", "MARKER_WORDS.tsv.gz", "CATALOGUE.json"]
RESERVED = {"copy", "copy_id", "genome", "gene", "set", "contig", "start0", "end", "strand", "transcript", "model", "exons", "told_apart_by", "word", "place", "level", "exon_or_intron"}
UNREADABLE, NO_MODEL = "no readable sequence", "no gene model"
PLACES = {"CDS": W.CDS, "UTR": W.UTR, "donor": W.DONOR, "acceptor": W.ACCEPTOR, "intron": W.INTRON, "upstream": W.UPSTREAM}


def _pairs(v, what):
    out = {}
    for x in v:
        n, s, p = x.partition("=")
        if not s or not n or n in out:
            sys.exit(f"{what}: NAME=FILE expected, each name once: {x}")
        if not os.path.isfile(p):
            sys.exit(f"{what}: file not found: {p}")
        out[n] = p
    return out


def _add(sub, report_args):
    p = sub.add_parser("word-catalogue", help="marker words of listed genes: in coding exon, untranslated exon, splice sites, exon-exon junction, intron, upstream; "
                                              "each word has the finest level (copy, then your groups) that holds all its occurrences")
    p.add_argument("--genome", action="append", required=True, metavar="NAME=FASTA", help="repeat for every genome or haplotype; indexed FASTA (.fai beside it)")
    p.add_argument("--gff", action="append", required=True, metavar="NAME=GFF3", help="gene annotation of the same genome")
    p.add_argument("--genes", required=True, help="table genome, gene (ID in the GFF3), set, group columns [, copy_id, transcript]. Rows with an empty set are not reported but "
                                                  "count when a word is searched: list every member of every group")
    p.add_argument("--levels", default="", help="group columns of --genes from fine to coarse, comma-separated, e.g. ancestral_group,cluster,family")
    p.add_argument("-k", type=int, default=31)
    p.add_argument("--sample", type=int, default=1, help="count 1 in S of the words of the places not listed under --exact-places (1 = count all; 2, 4, 8, 16 ...)")
    p.add_argument("--exact-places", dest="exact_places", default="CDS,UTR,donor,acceptor", help="with --sample above 1: places counted in full (junctions always are)")
    p.add_argument("--exact-sets", dest="exact_sets", default="", help="with --sample above 1: sets whose exact places are counted in full (default: every set)")
    p.add_argument("--upstream", type=int, default=2000, help="bases before the gene, cut at the next gene")
    p.add_argument("--min-intron", dest="min_intron", type=int, default=10, help="exon pieces closer than this are one exon")
    p.add_argument("--other-genes", dest="other_genes", choices=["all", "listed"], default="all", help="genes that cut the upstream region and whose transcripts can carry a junction word: "
                                                                                                          "every gene of the GFF3, or only those in --genes")
    p.add_argument("--min-words", dest="min_words", type=int, help="copy-specific words needed to tell a copy apart (default k: a single-base difference changes up to k words)")
    p.add_argument("--map", dest="map_", action="append", default=[], metavar="COLUMN=VALUE", help="exact word map of the genes with this value, e.g. cluster=C12")
    p.add_argument("--write-words", dest="write_words", action="store_true", help="write every exactly counted word that is not `not specific` (large)")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=1, help="random words that should be in no genome")
    p.add_argument("--out", required=True)


def load(a):
    """-> loci, groups per locus, group labels per annotated gene, genome index per gene, transcripts of the annotation, table"""
    G, F = _pairs(a.genome, "--genome"), _pairs(a.gff, "--gff")
    if set(G) != set(F):
        sys.exit("--genome and --gff must name the same genomes")
    T = _tsv(a.genes, dtype=str, keep_default_na=False)
    lv = [x for x in a.levels.split(",") if x]
    _need(T, ["genome", "gene", "set", *lv], "--genes")
    if len(set(lv)) != len(lv) or len(lv) > 6:
        sys.exit("--levels: at most six different columns")
    bad = [x for x in lv if x in RESERVED or x.startswith(("words_", "copy_specific_", "CDS_words", "level_", "sampled_", "longest_run", "count_"))]
    if bad or len({x.replace("_", " ") for x in lv}) != len(lv):
        sys.exit(f"--levels: {bad[0] if bad else 'two columns differ only by _ and blank'}: this name is used by the output tables, rename the column")
    if [p for p in G.values() if str(p).endswith(".gz")]:
        sys.exit("--genome: give an unpacked FASTA with its .fai")
    if not T.genome.isin(G).all():
        sys.exit(f"--genes: genome {T.genome[~T.genome.isin(G)].iloc[0]} not given with --genome")
    if T.duplicated(["genome", "gene"]).any():
        sys.exit("--genes: a gene occurs twice in one genome")
    if "copy_id" not in T:
        T["copy_id"] = T.genome + ":" + T.gene
    if T.copy_id.duplicated().any() or (T.copy_id == "").any():
        sys.exit("--genes: copy_id must be given and different for every row")
    if not (T.set != "").any():
        sys.exit("--genes: no row has a set, nothing to report")
    fai = {h: core.read_fai(p) for h, p in G.items()}
    if [h for h in fai if not fai[h]]:
        sys.exit(f"--genome {[h for h in fai if not fai[h]][0]}: no .fai beside the FASTA")
    ann = {}
    for h, p in F.items():
        try:
            ann[h] = W.read_gff(p)
        except ValueError as e:
            sys.exit(f"--gff {h}: {e}")
        bad = {v[0] for v in ann[h][0].values()} - set(fai[h])
        if bad:
            sys.exit(f"--gff {h}: contig {sorted(bad)[0]} is not in the FASTA")
        bad = sorted(g for g, v in ann[h][0].items() if v[2] > fai[h][v[0]][0])
        if bad:
            sys.exit(f"--gff {h}: gene {bad[0]} ends behind its contig: GFF3 and FASTA are not of the same assembly")
        g = T.gene[T.genome == h]
        if not g.isin(ann[h][0]).all():
            sys.exit(f"--genes: {int((~g.isin(ann[h][0])).sum())} gene(s) not in the GFF3 of {h}, first {g[~g.isin(ann[h][0])].iloc[0]}")
    row = {(h, g): i for i, (h, g) in enumerate(zip(T.genome, T.gene))}
    keys = [k for h in G for k in ((h, g) for g in ann[h][0]) if a.other_genes == "all" or k in row]
    num = {k: i for i, k in enumerate(keys)}
    near = {}
    for h in G:
        d = pd.DataFrame([(*ann[h][0][g][:3], g) for hh, g in keys if hh == h], columns=["c", "s", "e", "g"])
        near.update({(h, c): x for c, x in d.groupby("c")})
    loci, transcripts = [], []
    for r in T.itertuples():
        genes, tx, ex, cd = ann[r.genome]
        g = genes[r.gene]
        try:
            t, how, e, c = W.choose_model(sorted(tx.get(r.gene, [])), ex, cd, a.min_intron, getattr(r, "transcript", ""))
        except ValueError as x:
            sys.exit(f"--genes, {r.copy_id}: {x}")
        o = near[(r.genome, g[0])]
        m = o.g.values != r.gene
        up = W.upstream(g, (o.s.values[m], o.e.values[m]), a.upstream, fai[r.genome][g[0]][0]) if a.upstream > 0 else (g[1], g[1])
        loci.append(dict(genome=r.genome, contig=g[0], start0=g[1], end=g[2], strand=g[3], exons=e, cds=c, up=up, set=r.set, gene=num[(r.genome, r.gene)], transcript=t, how=how))
    for h, g in keys:
        _g, tx, ex, cd = ann[h]
        seen = set()
        for t in tx.get(g, []):
            e = tuple(W.merge(ex.get(t) or cd[t], a.min_intron))
            if e not in seen:
                seen.add(e)
                transcripts.append((num[(h, g)], h, ann[h][0][g][0], list(e)))
    own = lambda c, ids: pd.factorize(np.where(c != "", "g|" + c, "own|" + ids))[0].astype(np.int64)
    groups = [np.arange(len(T), dtype=np.int64)] + [own(T[c], T.copy_id) for c in lv]
    lab = {k: i for k, i in row.items()}
    A = [np.arange(len(keys), dtype=np.int64)]
    for c in lv:
        v = T[c].tolist()
        A.append(pd.factorize(np.array([f"g|{v[lab[k]]}" if k in lab and v[lab[k]] else f"own|{i}" for i, k in enumerate(keys)], dtype=object))[0].astype(np.int64))
    gi = {h: i for i, h in enumerate(G)}
    return G, F, T, lv, loci, groups, A, np.array([gi[h] for h, _g in keys]), transcripts


def summary(c, T, sets, names):
    rows, S = [], c.S
    st = T.set.values

    def add(s, place, word, level, by, kind, rows_n):
        u, i = np.unique(word, return_index=True)
        l, n = level[u], len(u)
        P = np.stack([by[h][u] > 0 for h in c.names], 1)
        f = S if kind else 1
        for j, name in enumerate(names):
            m = l == j
            x = int(m.sum())
            lo, hi, slo, shi = W.interval(x, n, S) if kind and n else ("", "", "", "")
            one = P[m].sum(1) == 1
            rows.append([s, place, name, f"ESTIMATED (1 in {S} words, x {S})" if kind else "EXACT", x * f, lo, hi, *[int((one & P[m][:, g]).sum()) * f for g in range(len(c.names))],
                         int((P[m].sum(1) > 1).sum()) * f, x / n if n else np.nan, slo, shi, n, x])

    gp = c.lo[c.locus] + c.at
    cod = np.array([[r["cds"][0][0], r["cds"][0][0] + 3, r["cds"][-1][1] - 3, r["cds"][-1][1]] if r["cds"] else [-9 ** 9] * 4 for r in c.L], np.int64)
    minus = np.array([r["strand"] == "-" for r in c.L])
    for s in sets:
        inset = st[c.locus] == s
        for kind, use in ((0, c.is_exact), (1, c.is_sample)):
            if kind and S == 1:
                continue
            base = inset & use
            for place, codes in W.GROUPS:
                z = base & np.isin(c.feat, codes)
                if z.any() or kind == 1 or S == 1:
                    add(s, place, c.word[z], c.word_level, c.cnt, kind, 0)
            if kind == 0 and (S == 1 or c.exact_codes[W.CDS]) and base.any():
                for place, first in (("start codon (part of CDS)", True), ("stop codon (part of CDS)", False)):
                    m = minus[c.locus] == first
                    a, b = np.where(m, cod[c.locus, 2], cod[c.locus, 0]), np.where(m, cod[c.locus, 3], cod[c.locus, 1])
                    add(s, place, c.word[base & (c.feat < 2) & (a > 0 - 1) & (gp <= a) & (gp + c.k >= b)], c.word_level, c.cnt, 0, 0)
        z = st[c.jrow["locus"]] == s
        add(s, "junction", c.jrow["word"][z], c.j_level, c.j_by_genome, 0, 0)
    return pd.DataFrame(rows, columns=["set", "place", "level", "count_type", "different_words", "low95", "high95", *[f"only_in_{h}" for h in c.names], "in_several_genomes", "share_of_place",
                                       "share_low95", "share_high95", "words_counted_in_place", "words_counted"])


def intron_words(need, S):
    """copy-specific intron words needed; from a sample never one word alone"""
    return need if S == 1 else max(2, int(np.ceil(need / S)))


def copies(c, T, lv, names, need):
    n, S = len(T), c.S
    bc = lambda i, m: np.bincount(i[m], minlength=n)
    D = T[["copy_id", "genome", "gene", "set", *lv]].copy()
    for x in ("contig", "start0", "end", "strand", "transcript"):
        D[x] = [r[x] for r in c.L]
    D["model"] = [r["how"] for r in c.L]
    D["exons"] = [len(r["exons"]) for r in c.L]
    full = np.array([bool(s) for s in T.set])
    ex_sets, dark = c.counted, full & (c.readable == 0)                        # dark: only N, or shorter than one word
    nomod = np.array([r["how"] == "no model" for r in c.L])
    cop = c.level == 0
    ex = np.zeros(n)
    for name, codes in (("CDS", (W.CDS,)), ("UTR", (W.UTR,)), ("splice_sites", (W.DONOR, W.ACCEPTOR, W.BOTH))):
        z = c.is_exact & np.isin(c.feat, codes)
        D[f"words_{name}"], D[f"copy_specific_{name}"] = bc(c.locus, z), bc(c.locus, z & cop)
        if all(c.exact_codes[list(codes)]):
            ex += D[f"copy_specific_{name}"]
        else:
            D[f"words_{name}"] = D[f"copy_specific_{name}"] = np.nan
    jl = c.jrow["locus"]
    D["words_junction"], D["copy_specific_junction"] = np.bincount(jl, minlength=n), bc(jl, c.jrow["level"] == 0)
    ex += D.copy_specific_junction
    one = np.zeros(len(c.word), bool)                                          # once in the own genome, and there in no other reported gene
    gen = T.genome.values[c.locus]
    for h in c.names:
        m = gen == h
        rep = np.bincount(c.word[m & c.reported[c.locus]], minlength=len(c.N))
        one[m] = (c.cnt[h][c.word[m]] == 1) & (rep[c.word[m]] <= 1)
    D["CDS_words_single_in_own_genome"] = bc(c.locus, c.is_exact & (c.feat == W.CDS) & one)
    gap = np.full(n, np.nan)
    b = np.searchsorted(c.locus, np.arange(n + 1))
    for i in np.flatnonzero(ex_sets):
        s = slice(b[i], b[i + 1])
        m = (c.feat[s] < 2) & c.is_exact[s]
        if m.any():
            gap[i] = np.diff(np.flatnonzero(np.r_[True, cop[s][m], True])).max() - 1
    D["longest_run_of_exon_words_without_copy_specific"] = gap
    p = "" if S == 1 else "sampled_"
    use = c.is_exact if S == 1 else c.is_sample
    for name, code in (("intron", W.INTRON), ("upstream", W.UPSTREAM)):
        z = use & (c.feat == code)
        D[f"{p}words_{name}"], D[f"{p}copy_specific_{name}"] = bc(c.locus, z), bc(c.locus, z & cop)
    D[f"{p}words_all"] = bc(c.locus, use)
    for j, name in enumerate(names):
        D[f"{p}level_{name.replace(' ', '_')}"] = bc(c.locus, use & (c.level == j))
    intr = D[f"{p}copy_specific_intron"]
    many = intron_words(need, S)
    cds = D.copy_specific_CDS.fillna(-1)
    txt = "intron words" + (" (sample)" if S > 1 else "")
    none = "no copy-specific word in exons, none in the intron" + (" sample" if S > 1 else "")
    D["told_apart_by"] = np.select([~full, dark, nomod, ~ex_sets, cds >= need, ex >= need, intr >= many, (ex == 0) & (intr == 0)],
                                   ["", UNREADABLE, NO_MODEL, "not counted in full", "coding words", "UTR, splice-site or junction words", txt, none], "fewer than %d words" % need)
    cols = [x for x in D if x.startswith(("words_", "copy_specific_", "CDS_words")) and "junction" not in x and not (S == 1 and ("intron" in x or "upstream" in x or x == "words_all"))]
    D[cols] = D[cols].astype(float)
    D.loc[~ex_sets, cols] = np.nan
    body = [x for x in D if x.startswith(("words_", "copy_specific_", "CDS_words", "sampled_", "level_"))]
    D[body] = D[body].astype(float)
    part = [x for x in body if not x.endswith(("upstream", "words_all")) and "level_" not in x]
    D.loc[dark | nomod, part] = np.nan                                         # nothing could be read or placed: not 0
    D.loc[dark & (D[f"{p}words_all"] == 0), body] = np.nan                     # a gene shorter than a word can still have upstream words
    return D[full]


def profile(c, T, sets, size):
    """mean over genes with at least four exons of the share of copy-specific words, ten bins per segment; every gene counts once per bin"""
    st, use = T.set.values, c.is_exact if c.S == 1 else c.is_sample
    b = np.searchsorted(c.locus, np.arange(len(T) + 1))
    jo = np.argsort(c.jrow["locus"], kind="stable")
    jb = np.searchsorted(c.jrow["locus"][jo], np.arange(len(T) + 1))
    nb, ns = W.BINS, len(W.SEGMENTS)
    Z = {s: [np.zeros(ns * nb), np.zeros(ns * nb, np.int64), 0] for s in sets}
    for i, r in enumerate(c.L):
        e = r["exons"]
        if not r["set"] or len(e) < 4:
            continue
        s = slice(b[i], b[i + 1])
        u = use[s]
        f, k, sp = c.feat[s][u], c.num[s][u].astype(int), c.level[s][u] == 0
        p = c.at[s][u].astype(np.int64) + c.lo[i] + c.k // 2
        pl, ne = r["strand"] != "-", len(e)
        e = np.array(e if pl else e[::-1])
        g, q = np.full(len(f), -1), np.zeros(len(f))
        m = f == W.UPSTREAM
        g[m], q[m] = 0, 1 - ((r["up"][1] - p[m]) if pl else (p[m] - r["up"][0])) / max(size, 1)
        m = (f < 2) & (k > 0)
        j = k[m] - 1
        v = (p[m] - e[j, 0]) / (e[j, 1] - e[j, 0])
        q[m], g[m] = v if pl else 1 - v, np.where(j == 0, 1, np.where(j == ne - 1, 6, 3))
        m = f == W.INTRON
        j = k[m] - 1
        x0, x1 = (e[:-1, 1], e[1:, 0]) if pl else (e[1:, 1], e[:-1, 0])
        v = (p[m] - x0[j]) / (x1[j] - x0[j])
        q[m], g[m] = v if pl else 1 - v, np.where(j == 0, 2, np.where(j == ne - 2, 5, 4))
        g[f == W.DONOR], g[f == W.ACCEPTOR] = 7, 8
        m = g >= 0
        y = g[m] * nb + np.clip((q[m] * nb).astype(int), 0, nb - 1)
        t, o = np.bincount(y, minlength=ns * nb), np.bincount(y, weights=sp[m], minlength=ns * nb)
        w = jo[jb[i]:jb[i + 1]]
        t[9 * nb], o[9 * nb] = len(w), (c.jrow["level"][w] == 0).sum()
        m = t > 0
        z = Z[r["set"]]
        z[0][m] += o[m] / t[m]
        z[1][m] += 1
        z[2] += 1
    return pd.DataFrame([(s, Z[s][2], W.SEGMENTS[x // nb], x % nb, int(Z[s][1][x]), Z[s][0][x] / Z[s][1][x]) for s in sets for x in range(ns * nb) if Z[s][1][x]],
                        columns=["set", "genes_with_4_or_more_exons", "segment", "bin", "genes_in_bin", "mean_share_copy_specific"])


def word_map(c, T, names):
    rows = []
    b = np.searchsorted(c.locus, np.arange(len(T) + 1))
    iv = lambda v: ";".join(f"{x}-{y}" for x, y in v)
    for i in np.flatnonzero(c.mapped):
        n = int(max(c.hi[i] - c.lo[i] - c.k + 1, 0))
        l = np.full(n, len(names), np.int64)
        l[c.at[b[i]:b[i + 1]]] = c.level[b[i]:b[i + 1]]
        s = np.flatnonzero(np.r_[True, l[1:] != l[:-1]]) if n else []
        r = c.L[i]
        for x, y in zip(s, np.r_[s[1:], n] if n else []):
            rows.append((T.copy_id[i], r["genome"], r["contig"], r["start0"], r["end"], r["strand"], iv(r["exons"]), iv(r["cds"]), int(c.lo[i] + x), int(c.lo[i] + y), [*names, "no word"][l[x]]))
    return pd.DataFrame(rows, columns=["copy_id", "genome", "contig", "start0", "end", "strand", "exons", "cds", "from0", "to0", "level"])


def write_words(c, T, lv, names, path, header):
    """complete file or none: the final name is given after the last row"""
    part, n = path + ".unfinished", 0
    b, jo = np.searchsorted(c.locus, np.arange(len(T) + 1)), np.argsort(c.jrow["locus"], kind="stable")
    jb = np.searchsorted(c.jrow["locus"][jo], np.arange(len(T) + 1))
    nm, fe = np.array(names), np.array([x.replace(" ", "_") for x in W.FEATURES])
    last = len(names) - 1
    ju = np.unique(c.jrow["w"])
    with gzip.open(part, "wt", compresslevel=3, encoding="utf-8", newline="") as f:
        f.write("\n".join(header) + "\n" + "\t".join(["word", "copy_id", "genome", "contig", "start0", *lv, "place", "exon_or_intron", "level", *[f"count_{h}" for h in c.names]]) + "\n")
        for i in np.flatnonzero(T.set.values != ""):
            s = np.arange(b[i], b[i + 1])
            s = s[c.is_exact[s] & (c.level[s] < last)]
            q = jo[jb[i]:jb[i + 1]]
            q = q[c.jrow["level"][q] < last]
            d = pd.DataFrame(dict(word=np.r_[core.decode_kmers(c.index.kmers[c.word[s]], c.k), core.decode_kmers(ju[c.jrow["word"][q]], c.k)], copy_id=T.copy_id[i], genome=T.genome[i],
                                  contig=c.L[i]["contig"], start0=np.r_[c.lo[i] + c.at[s], c.jrow["at"][q]].astype(np.int64)))
            for x in lv:
                d[x] = T[x][i]
            d["place"], d["exon_or_intron"] = np.r_[fe[c.feat[s]], np.full(len(q), "junction")], np.r_[c.num[s], c.jrow["num"][q]].astype(np.int64)
            d["level"] = nm[np.r_[c.level[s], c.jrow["level"][q]].astype(int)]
            for h in c.names:
                d[f"count_{h}"] = np.r_[c.cnt[h][c.word[s]], c.j_by_genome[h][c.jrow["word"][q]]].astype(np.int64)
            d.to_csv(f, sep="\t", index=False, header=False, lineterminator="\n")
            n += len(d)
    os.replace(part, path)
    return n


def cmd(a):
    core.check_k(a.k)
    if a.k < 11:
        sys.exit("-k must be at least 11")
    if a.sample < 1 or a.sample & (a.sample - 1):
        sys.exit("--sample must be 1, 2, 4, 8, 16 ...")
    if a.upstream < 0 or a.min_intron < 0 or a.threads < 1:
        sys.exit("--upstream and --min-intron must not be negative, --threads at least 1")
    need = a.k if a.min_words is None else a.min_words
    if need < 1:
        sys.exit("--min-words must be at least 1")
    places = [x for x in a.exact_places.split(",") if x]
    if [x for x in places if x not in PLACES]:
        sys.exit(f"--exact-places: only {', '.join(PLACES)}")
    codes = {PLACES[x] for x in places} | ({W.BOTH} if {"donor", "acceptor"} & set(places) else set())
    old = [x for x in FILES if os.path.exists(os.path.join(a.out, x))]
    if old:
        sys.exit(f"--out {a.out} holds {old[0]} of an earlier run: give a new folder")
    t0 = time.time()
    log = lambda m: print(f"{time.time() - t0:5.0f} s  {m}", flush=True)
    G, F, T, lv, loci, groups, gg, gg_genome, transcripts = load(a)
    sets = list(dict.fromkeys(x for x in T.set if x))
    xs = [x for x in a.exact_sets.split(",") if x] or sets
    if set(xs) - set(sets):
        sys.exit(f"--exact-sets: {sorted(set(xs) - set(sets))[0]} is not a set of --genes")
    names = ["one copy", *[f"one {x.replace('_', ' ')}" for x in lv], "not specific"]
    ml = set()
    for x in a.map_:
        col, s, v = x.partition("=")
        if not s or col not in T:
            sys.exit(f"--map: COLUMN=VALUE with a column of --genes expected: {x}")
        hit = np.flatnonzero(T[col].values == v)
        if not len(hit):
            sys.exit(f"--map: no gene with {x}")
        ml |= set(hit.tolist())
    log(f"{len(T):,} listed genes, {int((T.set != '').sum()):,} reported; {len(gg[0]):,} genes of the annotation used")
    c = W.Catalogue(G, loci, groups, a.k, a.sample, xs, codes, sorted(ml), a.threads, log, a.seed)
    c.junctions(transcripts, gg, gg_genome)
    run = Run("word-catalogue", a.out, dict(genes=a.genes, **{f"gff_{h}": p for h, p in F.items()}), {k: v for k, v in vars(a).items() if k not in ("out", "mcmd", "cmd", "genes", "gff", "genome")}, EXPERIMENTAL)
    run.extra = ["# genomes: " + "; ".join(f"{h}={os.path.basename(p)} {os.path.getsize(p)} bytes, {len(c.fai[h])} contigs" for h, p in G.items()),
                 "# level = the finest group that holds every occurrence of the word in the genomes given; copy-specific = unique in these genomes, other individuals are not tested",
                 "# words are read on either strand; a word at two places of a gene counts at both; junction words found in a genome are `not specific`",
                 f"# told apart = at least {need} copy-specific words in exons, splice sites and junctions together, or {intron_words(need, a.sample)} {'sampled ' if a.sample > 1 else ''}intron words; upstream is not used",
                 "# a gene without a value in a group column is a group of its own; genome columns of junction words count the genes whose transcripts carry the word"]
    S = summary(c, T, sets, names)
    run.write(S, "WORDS_BY_PLACE.tsv")
    D = copies(c, T, lv, names, need)
    run.write(D, "COPIES.tsv")
    run.write(profile(c, T, sets, a.upstream), "PROFILE.tsv")
    if ml:
        run.write(word_map(c, T, names), "MAP.tsv")
    both = c.is_exact & c.is_sample & np.isin(c.feat, list(codes))
    ctl = [("random words found in a genome", c.neg_found, c.neg_n, "expected 0 for k of about 20 and more"),
           ("junction words of the reported genes also found in a genome", int(c.j_in_genome.sum()), len(c.j_in_genome), "counted as not specific"),
           ("genes without a gene model", sum(r["how"] == "no model" and bool(r["set"]) for r in loci), int((T.set != "").sum()), "no exon, intron or junction words"),
           ("reported genes without a readable word (only N, or shorter than one word)", int((c.reported & (c.readable == 0)).sum()), int((T.set != "").sum()), "word columns are empty, not 0"),
           ("spliced transcripts compared", c.n_transcripts, len(transcripts), "transcripts with one exon have no junction")]
    if a.sample > 1:
        e, s_ = c.is_exact & np.isin(c.feat, list(codes)), both
        share = lambda m: np.unique(c.word[m & (c.level == 0)]).size / np.unique(c.word[m]).size if m.any() else np.nan
        x, y = share(e), share(s_)
        ctl.append(("copy-specific share of the exact places: sample against full count", round(y, 5), round(x, 5), "the two numbers should agree"))
    run.write(pd.DataFrame(ctl, columns=["check", "value", "of", "note"]), "CHECKS.tsv")
    if a.write_words:
        log(f"{write_words(c, T, lv, names, os.path.join(a.out, 'MARKER_WORDS.tsv.gz'), run.header()):,} rows of marker words")
        run.written.append("MARKER_WORDS.tsv.gz")
    with open(os.path.join(a.out, "CATALOGUE.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(files=[*run.written], sampled_intron_words=intron_words(need, a.sample), k=a.k, sample=a.sample, genomes=list(G), levels=names, group_columns=lv, sets=sets, min_words=need, upstream=a.upstream), fh, indent=1)
    run.written.append("CATALOGUE.json")
    run.close()
    log("written")
    print(D.groupby("set", sort=False).told_apart_by.value_counts().to_string())


ports.register("word-catalogue", _add, cmd)


def _add_page(sub, report_args):
    p = sub.add_parser("word-catalogue-page", help="figure page (PNG, PDF) and table of values from the output folder of word-catalogue")
    p.add_argument("--catalogue", required=True, help="--out folder of word-catalogue")
    p.add_argument("--sets", default="", help="one or two sets, comma-separated; the first is used in panels A and E (default: the first two)")
    p.add_argument("--group-by", dest="group_by", default="", help="panel E: column of COPIES.tsv (default: the coarsest level)")
    p.add_argument("--groups", help="panel E: table value, label [, colour as #rrggbb]: only these groups, with a short label such as a number (default: the largest)")
    p.add_argument("--label", action="append", default=[], metavar="NAME=TEXT", help="plain text for a set, genome or column name, e.g. single_copy='single-copy genes'")
    p.add_argument("--map-title", dest="map_title", default="", help="title of panel D")
    p.add_argument("--dpi", type=int, default=300, help="below 200 the text can run a little wider than planned")
    p.add_argument("--out", required=True, help="output base path (no extension)")


def cmd_page(a):
    import re

    from . import wordpage as P
    if not os.path.isfile(os.path.join(a.catalogue, "CATALOGUE.json")):
        sys.exit("--catalogue: no CATALOGUE.json; give the --out folder of word-catalogue")
    lab = {}
    for x in a.label:
        n, s, t = x.partition("=")
        if not s or not n or not t:
            sys.exit(f"--label: NAME=TEXT expected: {x}")
        lab[n] = t
    G = None
    if a.groups:
        G = _tsv(a.groups, dtype=str, keep_default_na=False)
        _need(G, ["value", "label"], "--groups")
        if G.value.duplicated().any():
            sys.exit("--groups: a value occurs twice")
        if "colour" not in G:
            G["colour"] = ""
        if [c for c in G.colour if c and not re.fullmatch(r"#[0-9A-Fa-f]{6}", c)]:
            sys.exit("--groups: colour must look like #5b2a86")
    p = P.draw(a.catalogue, [x for x in a.sets.split(",") if x], a.group_by, G, lab, a.map_title)
    if G is not None:
        miss = sorted(set(G.value) - {v[1] for v in p.v if v[0] == "E"})
        if miss:
            print(f"{len(miss)} listed groups have no counted copy in this set and are not drawn: {', '.join(miss[:5])}")
    bad = p.problems()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    for x in ("png", "pdf"):
        p.fig.savefig(f"{a.out}.{x}", dpi=a.dpi)
    p.plt.close(p.fig)
    pd.DataFrame(p.v, columns=["panel", "item", "quantity", "value", "source"]).to_csv(a.out + "_VALUES.tsv", sep="\t", index=False, lineterminator="\n")
    print(f"written {a.out}.png, .pdf, _VALUES.tsv; {len(p.v)} values; text problems {len(bad)}")
    for b in bad[:10]:
        print("  text", *b, sep=" | ")


ports.register("word-catalogue-page", _add_page, cmd_page)
