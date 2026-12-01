"""Round F-C07b: the BUSCO single-copy control set from the miniprot inventory (author decision of 2026-11-30: both control
sets are of record). Reference side only.

  python fc07b_busco_controlset.py inventory   genes once in both haplotypes, genes in the v1.0.2 masked intervals, CDS words (no scan)
  python fc07b_busco_controlset.py measure     time the uniqueness scan on ONE contig, project the whole reference, stop
  python fc07b_busco_controlset.py build       the scan (count cache) and the control set: words (CDS 31-mers of Gar, unique in Gar),
                                               gene intervals of both haplotypes for depth, manifest with filters and GC-class counts
Inputs: miniprot alignments of BUSCO single-copy proteins on fClaHyb_Gar_LG / fClaHyb_Mac_LG (v1.0 frames; the contigs have the same
names and lengths in v1.0.2, checked here), reference = fClaHyb v1.0.2 combined. Exclusion: the two v1.0.2 masked intervals.
NOT applied (no BED of record was given to this round; the builder takes them as named filters): segmental duplications, gene-family
clusters, centromere candidates, gaps (>= 200 kb), 3 Mb from chromosome ends, uniqueness in the RefSeq C. gariepinus assembly.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import nkmer  # noqa: E402
from nkmer import core  # noqa: E402

REF = r"D:\fClaHyb_v1.0.2_2026-11-29\fClaHyb_v1.0.2_GarMac_LG.fa"
MASK = r"D:\fClaHyb_v1.0.2_2026-11-29\MASK_INTERVALS_v1.0.2.bed"
GFF = {h: rf"F:\data\Siluriformes_comparative_v1.0\_synteny_geneanchor_miniprot\REDO_2026_final_frames\bed\fClaHyb_{h}_LG.busco_miniprot.gff" for h in ("Gar", "Mac")}
V10 = {"Gar": r"F:\data\fClaHyb_func_annotation_v1.0\fClaHyb_Gar\fClaHyb_Gar_genome\fClaHyb_Gar_LG.fa"}
CACHE = r"D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\cache"
OUT = r"D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\F-C07b_2026-11-30\control_sets"
PANEL = r"D:\worklines_2026-11-26\W25_miR430_seed_test\kmer\final_panel.tsv"
HAP = {"Gar": "C_gar_", "Mac": "C_mac_"}
K = 31


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def candidates():
    fai = core.read_fai(REF)
    f10 = core.read_fai(V10["Gar"])
    assert all(fai[c][0] == v[0] for c, v in f10.items()), "v1.0 Gar contig lengths differ from v1.0.2"
    genes, exons = {}, {}
    for h, p in GFF.items():
        genes[h], exons[h] = nkmer.read_miniprot_gff(p)
    ok = None
    for h, g in genes.items():
        ids = set(g.gene_id[~g.gene_id.duplicated(keep=False)])
        log(f"{h}: {g.gene_id.nunique():,} BUSCO ids aligned, {len(ids):,} with exactly one rank-1 alignment")
        ok = ids if ok is None else ok & ids
    masked = set()
    for h, g in genes.items():
        g = g[g.gene_id.isin(ok)]
        _k, tab, _r = nkmer.filter_control_intervals([(r.contig, r.start0, r.end, r.gene_id) for r in g.itertuples()], None, {"mask": (MASK, 0)})
        masked |= set(tab[~tab.kept].label)
    use = ok - masked
    words = []
    for c, s, e, g in exons["Gar"]:
        if g in use:
            words.append(core.kmers_of(core.fetch(REF, fai, c, s, e), K)[0])
    cand = np.unique(np.concatenate(words))
    log(f"once in both: {len(ok):,}; in the v1.0.2 masked intervals: {len(masked)} ({sorted(masked)}); used: {len(use):,}; "
        f"Gar CDS words (distinct, before the uniqueness screen): {cand.size:,}")
    return fai, cand, len(use)


def main(mode):
    os.makedirs(OUT, exist_ok=True)
    if mode in ("inventory", "measure"):
        fai, cand, n = candidates()
        gc = np.bincount(core.gc_count(cand, K), minlength=32)
        print("GC classes (G+C of 31) of the candidate words:", gc.tolist())
        if mode == "measure":
            name = "C_gar_LG15"
            t0 = time.time()
            seq = core.fetch(REF, fai, name, 0, fai[name][0])
            res = core.scan_sequences([(name, seq)], K, core.KmerIndex(cand), True, 1_000_000, None, 2)
            dt = time.time() - t0
            total = sum(v[0] for v in fai.values())
            log(f"{name}: {len(seq):,} bp in {dt:.1f} s with 2 threads = {len(seq) / dt / 1e6:.2f} Mb/s; hits {res.hit_idx.size:,}")
            log(f"projection: {total / (len(seq) / dt) / 60:.1f} min for the whole reference; hit arrays about {res.hit_idx.size / len(seq) * total * 20 / 1e6:.0f} MB")
        return
    t0 = time.time()
    cs, G = nkmer.build_miniprot_busco_controlset(GFF, REF, HAP, k=K, word_haplotype="Gar", cache_dir=CACHE, log=log,
                                                  settings=nkmer.Settings(threads=2), exclusions={"v1.0.2_masked_intervals": (MASK, 0)})
    p = cs.write(OUT)
    G.to_csv(os.path.join(OUT, "BUSCO_miniprot_both_haplotypes.genes.tsv"), sep="\t", index=False, lineterminator="\n")
    man = cs.manifest()
    log("written", p, f"({time.time() - t0:.0f} s)")
    P = pd.read_csv(PANEL, sep="\t")
    P["gcb"] = (P.gc * 31).round().astype(int)
    tab = pd.DataFrame(dict(gc_class=np.arange(32), BUSCO_miniprot_both_haplotypes=np.bincount(cs.gc, minlength=32),
                            W25_genome_unique_words=np.bincount(P.gcb[P.set == "control"], minlength=32)))
    for cl in ("hairpin", "junction", "spacer"):
        tab[f"mir430_{cl}_words"] = np.bincount(P.gcb[(P.set == "panel") & (P["class"] == cl)], minlength=32)
    for n in ("BUSCO_miniprot_both_haplotypes", "W25_genome_unique_words"):
        tab[f"{n}_below_200"] = tab[n] < 200
    tab.to_csv(os.path.join(OUT, "GC_class_counts_BUSCO_vs_W25_vs_miR430.tsv"), sep="\t", index=False, lineterminator="\n")
    print(json.dumps({k_: v for k_, v in man.items() if k_ not in ("gc_class_counts",)}, indent=1)[:3000])
    print(tab.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "inventory")
