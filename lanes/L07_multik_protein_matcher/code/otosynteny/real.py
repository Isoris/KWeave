"""The bounded real computation on the 17,614 Gar-Mac one-to-one pairs: existing tables only, no alignment, no tree.

Gene set: the proteome the pairs were defined on = the OrthoFinder input proteomes orthofinder_inputs_v5_noX
(one representative protein per LiftOn gene: 24,074 Gar and 22,997 Mac genes), placed with the LiftOn GFF
(mRNA record of the representative isoform). Rank = order among these genes on the chromosome.
Nothing outside the output folder is written; the original tables are read only.
"""
import gzip
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aamultik import legacy as aalegacy                  # noqa: E402
from aamultik.pipeline import read_fasta                 # noqa: E402,F401
from . import core, analysis                             # noqa: E402

B_ = "F:/data/Siluriformes_comparative_v1.0/"
O_ = B_ + "_orthogroup_pairs_divergence_2026-10-29/"
A_ = "F:/data/fClaHyb_func_annotation_v1.0/"
PATHS = {
    "pairs": O_ + "pairs_1to1_divergence_17sp.tsv",
    "id_map": B_ + "_panel_annotations_2026-10/orthofinder_inputs_v5_noX/ID_MAP.tsv",
    "proteome_gar": B_ + "_panel_annotations_2026-10/orthofinder_inputs_v5_noX/Clarias_gariepinus.faa",
    "proteome_mac": B_ + "_panel_annotations_2026-10/orthofinder_inputs_v5_noX/Clarias_macrocephalus.faa",
    "gff_gar": A_ + "fClaHyb_Gar/fClaHyb_Gar_genes_lifton/fClaHyb_Gar.lifton.sorted.gff3.gz",
    "gff_mac": A_ + "fClaHyb_Mac/fClaHyb_Mac_genes_lifton/fClaHyb_Mac.lifton.sorted.gff3.gz",
    "orthogroups": B_ + "_orthofinder_galaxy_17sp_bins_2026-10-29/Orthogroups_global17.tsv",
    "gaps_gar": [A_ + "fClaHyb_Gar/fClaHyb_Gar_genome/fClaHyb_Gar_LG.gaps.fromFASTA.bed"],
    "gaps_mac": [A_ + "fClaHyb_Mac/fClaHyb_Mac_genome/fClaHyb_Mac_LG.gaps.fromFASTA.bed",
                 A_ + "fClaHyb_Mac/fClaHyb_Mac_genome/fClaHyb_Mac_LG.gaps.detgaps.bed"],
    "excluded_bed": "F:/data/manuscript_ready/_assembly/known_assembly_duplicates_2026-10-31.bed",
    "rbh_gar_vs_mac": O_ + "rbh/gar_vs_mac.tsv",
    "rbh_mac_vs_gar": O_ + "rbh/mac_vs_gar.tsv",
    "rbh_code": O_ + "code/s4_rbh_vs_og_and_nonpairs.py",
    "genespace_synhits": "D:/worklines_2026-11-27/W32/genespace_run/syntenicHits/fClaHybGar_vs_fClaHybMac.synHits.txt.gz",
    "quintiles_id_global": O_ + "pairs_quintiles_id_global.tsv",
    "quintiles_jaccard4": O_ + "pairs_quintiles_jaccard4.tsv",
    "legacy_synteny_support": O_ + "pairs_1to1_synteny_support.tsv",
    "enrich_code": O_ + "code/s3_quintiles_enrichment.py",
    "enrich_domain_tables": B_ + "_domain_comparison_2026-10-28/tables/",
    "enrich_domain_names": O_ + "domain_names.tsv",
    "enrich_original_dir": O_,
}
DATE = "2026-11-29"


def _bed(paths, prefix=None):
    out = {}
    for p in ([paths] if isinstance(paths, str) else paths):
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("#") or not line.strip():
                    continue
                x = line.rstrip("\n").split("\t")
                if len(x) >= 3 and int(x[2]) > int(x[1]) and (prefix is None or x[0].startswith(prefix)):
                    out.setdefault(x[0], []).append((int(x[1]), int(x[2])))
    return {c: sorted(v) for c, v in out.items()}


def _gff_genes(path, wanted):
    """{mRNA id: (chrom, start, end, strand, gene name)} for the wanted mRNA ids"""
    out = {}
    with gzip.open(path, "rt") as fh:
        for line in fh:
            f = line.split("\t")
            if len(f) > 8 and f[2] == "mRNA":
                i = re.search(r"ID=([^;]+)", f[8]).group(1)
                if i in wanted:
                    g = re.search(r"(?:^|;)gene=([^;\n]+)", f[8])
                    out[i] = (f[0], int(f[3]), int(f[4]), f[6], g.group(1) if g else "")
    return out


def load(paths=None):
    p = dict(PATHS, **(paths or {}))
    P = pd.read_csv(p["pairs"], sep="\t")       # default parser, so the pass-through columns are written as before
    idm = pd.read_csv(p["id_map"], sep="\t")
    og = pd.read_csv(p["orthogroups"], sep="\t", dtype=str).fillna("")
    gen, gname = {}, {}
    for tag, sp, gff in (("gar", "Clarias_gariepinus", p["gff_gar"]), ("mac", "Clarias_macrocephalus", p["gff_mac"])):
        d = idm[idm.species == sp]
        pos = _gff_genes(gff, set(d.default_id))
        missing = [x for x in d.default_id if x not in pos]
        if missing:
            raise ValueError("%d %s proteome genes have no mRNA record in the GFF, e.g. %s" % (len(missing), tag, missing[0]))
        g2og = {}
        for o, cell in zip(og["Orthogroup"], og[sp]):
            for x in cell.split(", "):
                if x:
                    g2og[x] = o
        recs = [dict(id=v4, chrom=pos[de][0], start=pos[de][1], end=pos[de][2], strand=pos[de][3], og=g2og.get(v4, ""))
                for v4, de in zip(d.id_v4, d.default_id)]
        gen[tag] = core.Genome(recs)
        gname[tag] = {v4: pos[de][4] for v4, de in zip(d.id_v4, d.default_id)}
    excl = _bed(p["excluded_bed"])
    return dict(paths=p, P=P, A=gen["gar"], B=gen["mac"], gname=gname,
                gaps_a=_bed(p["gaps_gar"]), gaps_b=_bed(p["gaps_mac"]),
                excl_a={c: v for c, v in excl.items() if c.startswith("C_gar")}, excl_b={c: v for c, v in excl.items() if c.startswith("C_mac")})


# ------------------------------------------------------------------------------- existing evidence, joined
def reproduce_j4(P, paths):
    """OTO.I001: recompute the stored jaccard4 of every pair with the frozen legacy function"""
    seqs = read_fasta(paths["proteome_gar"])
    seqs.update(read_fasta(paths["proteome_mac"]))
    return np.array([aalegacy.legacy_j4_distinct_set(aalegacy.legacy_prepare(seqs[a]), aalegacy.legacy_prepare(seqs[b]))
                     for a, b in zip(P.gar_id, P.mac_id)])


def rbh_pairs(paths):
    """OTO.I003: reciprocal best hits with the rule of s4_rbh_vs_og_and_nonpairs.py (its best() function, cut out
    of the live script: >= 30% identity, best bit score per query, reciprocal)"""
    best = aalegacy.load_live_functions(paths["rbh_code"], ["cols", "best"], {"pd": pd})["best"]
    gm, mg = best(paths["rbh_gar_vs_mac"]), best(paths["rbh_mac_vs_gar"])
    return {(g, m) for g, m in gm.items() if mg.get(m) == g}, gm, mg


def genespace(paths, gname, P):
    """OTO.I004: GENESPACE syntenic hits Gar vs Mac for the pairs (gene names of the GFF). Columns:
    gs_hit (the pair is a syntenic hit), gs_anchor (isAnchor), gs_block, gs_block_anchors (anchors in that block),
    gs_same_og (GENESPACE's own orthogroup run). GENESPACE reads the same LiftOn gene models: it is a second
    synteny method, not evidence independent of the annotation."""
    d = pd.read_csv(paths["genespace_synhits"], sep="\t", usecols=["id1", "id2", "sameOG", "isAnchor", "blkID"])
    d["g1"] = d.id1.str.replace(r"^fClaHybGar_", "", regex=True)
    d["g2"] = d.id2.str.replace(r"^fClaHybMac_", "", regex=True)
    nblk = d[d.isAnchor].groupby("blkID").size().to_dict()
    key = {(a, b): (bool(an), blk, bool(so)) for a, b, an, blk, so in zip(d.g1, d.g2, d.isAnchor, d.blkID, d.sameOG)}
    rows = []
    for g, m in zip(P.gar_id, P.mac_id):
        k = key.get((gname["gar"][g], gname["mac"][m]))
        rows.append((int(k is not None), int(k[0]) if k else 0, k[1] if k else "", int(nblk.get(k[1], 0)) if k else 0, int(k[2]) if k else 0))
    return pd.DataFrame(rows, columns=["gs_hit", "gs_anchor", "gs_block", "gs_block_anchors", "gs_same_og"]), len(d), len(nblk)


# ----------------------------------------------------------------------------------- downstream analyses
def spearman(x, y):
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    return float(d.corr(method="spearman").iloc[0, 1]) if len(d) > 2 else np.nan


def divergence_summary(W, label, d):
    """OTO.I014: the divergence summary of the pairs table (s1: describe() of id_global, id_aligned, jaccard4,
    coverage; Spearman id_global vs jaccard4) on a subset"""
    r = dict(W=W, pair_set=label, n_pairs=len(d), n_with_identity=int(d.id_global.notna().sum()))
    for c in ("id_global", "id_aligned", "jaccard4", "coverage"):
        x = d[c].dropna()
        q = x.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).values if len(x) else [np.nan] * 5
        r.update({c + "_mean": x.mean() if len(x) else np.nan, c + "_p05": q[0], c + "_p25": q[1], c + "_median": q[2],
                  c + "_p75": q[3], c + "_p95": q[4]})
    r["spearman_id_global_vs_jaccard4"] = spearman(d.id_global, d.jaccard4)
    r["spearman_id_aligned_vs_jaccard4"] = spearman(d.id_aligned, d.jaccard4)
    return r


class Enrichment:
    """OTO.I015: the Pfam enrichment of s3_quintiles_enrichment.py, run through its own functions (load, bh,
    quintiles, enrich cut out of the live script) on a subset of pairs."""

    def __init__(self, paths, P):
        from scipy.stats import fisher_exact
        need = [paths["enrich_code"], paths["enrich_domain_names"], paths["enrich_domain_tables"] + "Gar_ipr578_per_protein.tsv",
                paths["enrich_domain_tables"] + "Mac_ipr578_per_protein.tsv"]
        self.missing = [x for x in need if not os.path.exists(x)]
        if self.missing:
            return
        nm = pd.read_csv(paths["enrich_domain_names"], sep="\t")
        self.name = {(r.db, r.acc): r.name for r in nm.itertuples()}
        ns = {"pd": pd, "np": np, "fisher_exact": fisher_exact, "T": paths["enrich_domain_tables"], "name": self.name}
        f = aalegacy.load_live_functions(paths["enrich_code"], ["load", "bh", "quintiles", "enrich"], ns)
        self.quintiles, self.enrich = f["quintiles"], f["enrich"]
        G, M = f["load"]("Gar"), f["load"]("Mac")
        P = P.copy()
        gk = P.gar_default.str.replace("rna-", "", regex=False)
        mk = P.mac_default.str.replace("rna-", "", regex=False)
        P["g_in"], P["m_in"] = gk.isin(G.index), mk.isin(M.index)
        out = []                                             # same rule as s3 fam(): the pair carries a family if either copy does
        for a, b in zip(gk, mk):
            s = set()
            for tab, k in ((G, a), (M, b)):
                if k in tab.index:
                    v = tab.at[k, "pfam_accessions"]
                    if isinstance(v, str) and v:
                        s.update(v.split(";"))
            out.append(s)
        P["pfam"] = out
        self.base = P[P.g_in & P.m_in & P.id_global.notna()].copy()

    def run(self, df, qcol, q):
        return self.enrich(df, qcol, q, "pfam")
