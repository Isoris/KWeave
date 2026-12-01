"""Builders and filters of control sets (round F-C07b, requests R06 / R07 / R09 / R14 / R15 of lane L17).

filter_control_intervals  named, recorded exclusion filters: distance to each exclusion layer (segmental duplications,
                          gene clusters, centromere candidates, gaps, masked intervals, ...), distance to chromosome
                          ends; every dropped interval is listed with its reason.
read_miniprot_gff         miniprot GFF (mRNA + CDS, Target=<protein>): one gene per protein alignment, CDS as exons.
build_gene_controlset     single-copy genes present ONCE in every haplotype -> words (exon or gene words of the reads'
                          haplotype, unique there; optionally unique in alternate genomes) + intervals for depth.
                          The copy number of such a gene is ASSUMED one per haploid genome: the definition says so.
build_miniprot_busco_controlset   the BUSCO set from miniprot alignments of BUSCO proteins (no BUSCO full table of the
                          deposited haplotypes exists on disk, 2026-11-30).
neg_control_rows          NEG- rows for real reads: the control set split in parts (by chromosome / gene when given),
                          each part normalised by the rest (expected 1: the spread is the noise floor of a ratio).
neg_absent_row            NEG- row: words absent from the reference (count must be about 0).
kmer_survival             control k-mer depth / depth expected from the read bases: per-fish word survival.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import core
from .normalise import ControlSet, make_gc_model


def _bed_or_list(x):
    return core.read_bed(x) if isinstance(x, str) else [(c, int(s), int(e), (l[0] if l else "")) for c, s, e, *l in x]


def filter_control_intervals(intervals, contig_lengths=None, exclusions=None, end_margin=0):
    """intervals: [(contig, start0, end, label)]. exclusions: {name: (BED path or interval list, min_distance_bp)};
    an interval closer than min_distance to any interval of that layer is dropped with reason '<name>(<distance>)'.
    end_margin: minimum distance to both contig ends (needs contig_lengths).
    Returns (kept list, table of every interval with kept True / False and the reasons, filter record dict)."""
    exclusions = exclusions or {}
    layers = {}
    for name, (src, dist) in exclusions.items():
        per = {}
        for c, s, e, _l in _bed_or_list(src):
            per.setdefault(c, []).append((s, e))
        layers[name] = ({c: (np.array(sorted(v))[:, 0], np.maximum.accumulate(np.array(sorted(v))[:, 1])) for c, v in per.items()}, int(dist))
    rows, kept = [], []
    for c, s, e, *l in intervals:
        label = l[0] if l else ""
        why = []
        if end_margin and contig_lengths is not None:
            if s < end_margin or e > contig_lengths[c] - end_margin:
                why.append(f"contig_end(<{end_margin})")
        for name, (per, dist) in layers.items():
            if c in per:
                st, en = per[c]
                i = np.searchsorted(st, e + dist, side="left") - 1          # last layer interval starting before e + dist
                if i >= 0 and en[i] > s - dist:
                    why.append(f"{name}(<{dist})" if dist else f"{name}(overlap)")
        rows.append(dict(contig=c, start0=int(s), end=int(e), label=label, kept=not why, reasons=";".join(why)))
        if not why:
            kept.append((c, int(s), int(e), label))
    record = dict(end_margin=int(end_margin), layers={n: dict(source=(src if isinstance(src, str) else f"{len(src)} intervals"), min_distance=int(d))
                                                      for n, (src, d) in exclusions.items()},
                  n_in=len(rows), n_kept=len(kept))
    return kept, pd.DataFrame(rows), record


def read_miniprot_gff(path, rank=1, id_after_last_dot=True):
    """miniprot GFF -> (genes DataFrame: gene_id [the protein named in Target=], contig, start0, end, strand, identity,
    n_alignments [alignments of that protein at the chosen rank], exons list [(contig, start0, end, gene_id)]).
    id_after_last_dot: the gene id is the part of the protein name after its last '.', i.e. the BUSCO id
    (GCA_..._Clarias_gariepinus.100028at7898 and GCA_..._Clarias_macrocephalus.100028at7898 are the same BUSCO gene
    aligned from two protein sets)."""
    genes, exons, parent = [], [], {}
    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9 or f[2] not in ("mRNA", "CDS"):
                continue
            att = dict(x.split("=", 1) for x in f[8].split(";") if "=" in x)
            if int(att.get("Rank", 1)) != rank:
                continue
            if f[2] == "mRNA":
                gid = att.get("Target", att.get("ID", "")).split(" ")[0]
                if id_after_last_dot:
                    gid = gid.rsplit(".", 1)[-1]
                parent[att.get("ID", "")] = gid
                genes.append(dict(gene_id=gid, contig=f[0], start0=int(f[3]) - 1, end=int(f[4]), strand=f[6],
                                  identity=float(att.get("Identity", "nan"))))
            else:
                gid = parent.get(att.get("Parent", ""))
                if gid is not None:
                    exons.append((f[0], int(f[3]) - 1, int(f[4]), gid))
    G = pd.DataFrame(genes)
    if len(G):
        G["n_alignments"] = G.groupby("gene_id").gene_id.transform("size")
    return G, exons


def build_gene_controlset(genes: dict, reference, haplotypes: dict, k=31, word_haplotype=None, exons: dict = None,
                          cache_dir=None, name="single_copy_genes_both_haplotypes", uppercase_only=False, max_genes=0,
                          settings=None, log=None, exclusions=None, end_margin=0, alternate_references=None,
                          alternate_unique=False, source="", gene_kind="single-copy genes", id_column="gene_id"):
    """genes: {haplotype: DataFrame(gene id, contig, start0, end[, strand])}; a gene is used when it occurs exactly
    ONCE in the table of EVERY haplotype. exons: {haplotype: [(contig, start0, end, gene id)]} (words from exons;
    else from the gene interval). exclusions / end_margin: see filter_control_intervals (a gene dropped in any
    haplotype is dropped everywhere). alternate_references = {name: FASTA}: counts reported per word; with
    alternate_unique=True a word is kept only when it occurs exactly once in each (controls only: target panels are
    never filtered on alternate genomes). Returns (ControlSet, gene table with kept / reasons)."""
    from .cache import reference_counts
    from .markers import haplotype_of
    say = log or (lambda *_a: None)
    haps = list(genes)
    word_haplotype = word_haplotype or haps[0]
    fai = core.read_fai(str(reference))
    if fai is None:
        raise FileNotFoundError(f"no .fai next to the reference {reference}")
    lengths = {c: v[0] for c, v in fai.items()}
    ok = None
    for h, t in genes.items():
        ids = set(t[id_column][~t[id_column].duplicated(keep=False)])
        ok = ids if ok is None else ok & ids
    ids = sorted(ok or [])
    if max_genes:
        ids = ids[:max_genes]
    rows, drops, records = [], {}, {}
    for h, t in genes.items():
        t = t[t[id_column].isin(ids)].drop_duplicates(id_column).set_index(id_column).loc[ids]
        iv = []
        for g, r in zip(ids, t.itertuples()):
            if r.contig not in fai or haplotype_of(r.contig, haplotypes) != h:
                raise KeyError(f"gene {g}: contig {r.contig} is not a contig of haplotype {h} in {reference}")
            iv.append((r.contig, int(r.start0), int(r.end), f"{g}|{h}"))
        _kept, tab, records[h] = filter_control_intervals(iv, lengths, exclusions, end_margin)
        for g, r in zip(ids, tab.itertuples()):
            rows.append(dict(gene_id=g, haplotype=h, contig=r.contig, start0=r.start0, end=r.end, strand=getattr(t.loc[g], "strand", ""),
                             kept=r.kept, reasons=r.reasons))
            if not r.kept:
                drops.setdefault(g, []).append(f"{h}:{r.reasons}")
    G = pd.DataFrame(rows)
    G["kept"] = ~G.gene_id.isin(drops)
    G["reasons"] = G.gene_id.map(lambda g: " | ".join(drops.get(g, [])))
    kept_ids = [g for g in ids if g not in drops]
    keep_set = set(kept_ids)
    intervals = [(r.contig, int(r.start0), int(r.end), f"{r.gene_id}|{r.haplotype}") for r in G[G.kept].itertuples()]
    src = (exons[word_haplotype] if exons else
           [(r.contig, r.start0, r.end, r.gene_id) for r in G[(G.haplotype == word_haplotype)].itertuples()])
    words = []
    for c, s, e, g in src:
        if g not in keep_set:
            continue
        seq = core.fetch(str(reference), fai, c, s, e)
        if uppercase_only:
            seq = bytes(x if 65 <= x <= 90 else 78 for x in seq)
        words.append(core.kmers_of(seq, k)[0])
    cand = np.unique(np.concatenate(words)) if words else np.zeros(0, core.U64)
    say(f"[controlset] {len(kept_ids):,} genes once in all of {haps} after the filters ({len(ids) - len(kept_ids)} dropped); "
        f"{cand.size:,} candidate words")
    S = settings
    chunk, threads = (S.scan_chunk_bp if S else 1_000_000), ((S.threads or None) if S else None)
    ks, _counts, (h_i, h_c, _h_p), contigs, rep = reference_counts(cand, k, reference, cache_dir, "controlset:" + name, True, chunk,
                                                                 log=log, threads=threads)
    say(rep.line())
    hn = list(haplotypes)
    c_hap = np.array([hn.index(x) if (x := haplotype_of(c, haplotypes)) in hn else len(hn) for c in contigs], np.int64)
    per = np.bincount(h_i * (len(hn) + 1) + c_hap[h_c], minlength=ks.size * (len(hn) + 1)).reshape(ks.size, len(hn) + 1)
    keep = per[:, hn.index(word_haplotype)] == 1
    others = [i for i, h in enumerate(hn) if h != word_haplotype]
    both = keep & (np.all(per[:, others] == 1, axis=1) if others else True)
    alt_meta = {}
    for an, ap in (alternate_references or {}).items():
        _k, ac, _h, _c, arep = reference_counts(ks, k, ap, cache_dir, "controlset:" + name, False, chunk, log=log, threads=threads)
        say(arep.line())
        alt_meta[an] = dict(path=str(ap), n_words_count_1=int((ac == 1).sum()), n_words_count_0=int((ac == 0).sum()),
                            n_words_count_2plus=int((ac > 1).sum()), used_as_filter=bool(alternate_unique))
        if alternate_unique:
            keep &= ac == 1
    filt = dict(per_haplotype=records, n_genes_once_in_all_haplotypes=len(ids), n_genes_dropped_by_filters=len(ids) - len(kept_ids),
                alternate_genomes=alt_meta, uppercase_only=bool(uppercase_only))
    cs = ControlSet(
        name, k, ks[keep], intervals,
        definition=(f"{gene_kind} that occur exactly once in every haplotype table ({', '.join(haps)}), same id once in each; the "
                    f"copy number of such a gene is ASSUMED to be one per haploid genome (two per diploid fish); words = all {k}-mers "
                    f"of the {'exon intervals' if exons else 'gene intervals (no exon table given: introns included)'} of haplotype "
                    f"{word_haplotype}; intervals = the gene intervals of every haplotype"),
        source=source, reference_sha256=core.sha256_file(str(reference), memo_dir=cache_dir),
        screen=(f"exactly one occurrence in haplotype {word_haplotype} of the reference (exact count, both strands)"
                + ("".join(f"; exactly one occurrence in {a}" for a in alt_meta) if alternate_unique else "")),
        meta=dict(n_genes=len(kept_ids), n_candidate_words=int(cand.size), n_words_unique_own=int((per[:, hn.index(word_haplotype)] == 1).sum()),
                  n_words_unique_in_all_haplotypes=int(both.sum()), n_words_kept=int(keep.sum()), word_haplotype=word_haplotype,
                  words_from="exons" if exons else "gene_intervals", filters=filt,
                  genes_per_contig=G[G.kept & (G.haplotype == word_haplotype)].contig.value_counts().sort_index().to_dict()))
    return cs, G


def build_miniprot_busco_controlset(gffs: dict, reference, haplotypes: dict, k=31, word_haplotype=None, cache_dir=None,
                                    name="BUSCO_miniprot_both_haplotypes", words_from="exons", **kw):
    """BUSCO control set from miniprot alignments of BUSCO single-copy proteins: gffs = {haplotype: GFF path}.
    A gene is used when its protein has exactly one rank-1 alignment in every haplotype. words_from: 'exons' (CDS
    words) or 'genes' (the whole alignment span, introns included)."""
    genes, exons = {}, {}
    for h, p in gffs.items():
        g, e = read_miniprot_gff(p)
        genes[h], exons[h] = g, e
    return build_gene_controlset(genes, reference, haplotypes, k, word_haplotype, exons if words_from == "exons" else None, cache_dir,
                                 name, source="; ".join(f"{h}: {p}" for h, p in gffs.items()),
                                 gene_kind="BUSCO single-copy proteins aligned by miniprot (rank 1)", **kw)


# ------------------------------------------------------------------------------------------------ NEG- rows, survival

def neg_control_rows(gc, counts, sample="", control_set="", parts=5, groups=None, gc_model="class_trimmed_mean", seed=20261130,
                     **model_kw):
    """NEG- rows on the reads of one fish: the controls are split in `parts` (whole groups when `groups` is given, e.g.
    the chromosome or the gene of each control word; else at random), and each part is treated as a target of
    multiplicity 1 normalised by the REST: ratio of sums, expected 1. The spread over parts is the noise floor of a
    ratio made with this control set in this fish."""
    gc, counts = np.asarray(gc, np.int64), np.asarray(counts, float)
    rng = np.random.default_rng(seed)
    if groups is None:
        part = rng.integers(0, parts, gc.size)
        how = "random split of the control words"
    else:
        u, inv = np.unique(np.asarray(groups), return_inverse=True)
        part = rng.permutation(u.size)[inv] % parts
        how = f"split by group ({u.size} groups)"
    rows = []
    for p in range(parts):
        t = part == p
        if not t.any() or t.all():
            continue
        m = make_gc_model(gc_model, **model_kw).fit(gc[~t], counts[~t])
        D, _n, _b = m.depth(gc[t])
        ok = np.isfinite(D) & np.isfinite(counts[t]) & (D > 0)
        rows.append(dict(sample=sample, control_set=control_set, target=f"NEG-control_split_part{p + 1}_of_{parts}", estimator="ratio_of_sums",
                         estimate=float(counts[t][ok].sum() / D[ok].sum()) if ok.any() else np.nan, expected=1.0,
                         n_words=int(t.sum()), split=how, gc_model=getattr(m, "name", str(gc_model)),
                         estimand="NEG- control: single-copy control words of one part / control depth from the other parts (expected 1)"))
    return pd.DataFrame(rows)


def neg_absent_row(absent_counts, sample="", label="NEG-absent_words", control_depth=np.nan):
    """NEG- row: words that do not occur in the reference. Expected count about 0 (sequencing errors and real
    polymorphism can give a few)."""
    c = np.asarray(absent_counts, float)
    c = c[np.isfinite(c)]
    return pd.DataFrame([dict(sample=sample, target=label, n_words=int(c.size), n_words_seen=int((c > 0).sum()),
                              share_words_seen=round(float((c > 0).mean()), 6) if c.size else np.nan, sum_counts=float(c.sum()),
                              mean_count_per_word=float(c.mean()) if c.size else np.nan, control_depth=control_depth,
                              mean_over_control_depth=float(c.mean() / control_depth) if c.size and control_depth else np.nan,
                              expected=0.0, estimand="NEG- control: words absent from the reference counted in the reads (expected 0)")])


def kmer_survival(control_depth, n_bases, genome_bp, read_length, k=31):
    """Observed control word depth over the depth expected from the read bases: n_bases / genome x (L - k + 1) / L.
    Below 1 through sequencing errors, heterozygosity and reads that do not belong to the assembled haplotype."""
    exp = n_bases / genome_bp * (read_length - k + 1) / read_length
    return dict(expected_word_depth=exp, observed_control_depth=control_depth, kmer_survival=control_depth / exp if exp else np.nan)


def attach_sample_sheet(table: pd.DataFrame, sheet: pd.DataFrame, on="sample", columns=("family", "library", "read_length")):
    """Join family / batch columns of a sample sheet onto a per-fish table (R16). Missing fish stay NaN (never guessed)."""
    cols = [c for c in columns if c in sheet.columns]
    return table.merge(sheet[[on] + cols].drop_duplicates(on), on=on, how="left")
