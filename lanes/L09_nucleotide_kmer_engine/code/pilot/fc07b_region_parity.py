"""Round F-C07b: region-first read source against the full decode, on the three pilot fish (PARITY). Prepared by the coding
worker; the extraction itself runs samtools under WSL and is an EXECUTION STEP for another worker (needs --go).

  python fc07b_region_parity.py plan  [--genes 300]            no WSL: writes the region BED, prints the exact command per fish
                                                               (CramSource.dry_run) and the expected slice / time arithmetic
  python fc07b_region_parity.py extract --fish CGA315 --go     EXECUTION STEP (WSL): one `samtools view -M -L` + '*' per fish, slice
                                                               kept with its manifest, the W25 panel + controls counted under the
                                                               original policy and the duplicate / quality grid into a region cache
  python fc07b_region_parity.py parity                         no WSL: full-decode stores (lane L16) against the region stores:
                                                               per word class share recovered, words with loss, effect on each ratio
                                                               and estimate, with and without the unmapped reads; words outside the
                                                               slice are CENSORED (never 0); verdict under the PROPOSED criterion
Region list (CRAM frame = fClaHyb_Gar_LG v1.0): the W25 miR-430 interval +- 40 kb (the W25 padding) and the gene intervals of BUSCO
single-copy genes (miniprot, once in both haplotypes, outside the v1.0.2 masked intervals) +- 1 kb as INTERVAL controls: all of them,
or every n-th along the genome so that --genes of them are used (fewer CRAM containers are touched).
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, r"F:\data\_WL_GFC_SD_closure_2026-11-29\L16_kmer_three_fish_pilot\code")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import nkmer  # noqa: E402
from nkmer import core  # noqa: E402
from nkmer.readers import ReadPolicy  # noqa: E402
import w25_formula as W  # noqa: E402

BIG = r"D:\_WL_kmer_three_fish_pilot_2026-11-29"
FULL_CACHE = os.path.join(BIG, "cache")
OUT = r"D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\F-C07b_2026-11-30\region_parity"
REGION_CACHE = os.path.join(OUT, "cache_region_mode")
REF = r"F:\data\fClaHyb_func_annotation_v1.0\fClaHyb_Gar\fClaHyb_Gar_genome\fClaHyb_Gar_LG.fa"
CRAM_DIR = r"D:\fClaHyb_fish_full_cram_2026-11-15"
GFF = {h: rf"F:\data\Siluriformes_comparative_v1.0\_synteny_geneanchor_miniprot\REDO_2026_final_frames\bed\fClaHyb_{h}_LG.busco_miniprot.gff" for h in ("Gar", "Mac")}
MASK = r"D:\fClaHyb_v1.0.2_2026-11-29\MASK_INTERVALS_v1.0.2.bed"
PANEL_VERSION = "W25_final_panel_2026-11-27|31936_panel+365289_control|k31"
FISH = ["CGA315", "CGA248", "CGA310"]
A0, A1, PAD_ARRAY, PAD_GENE, K = 1442992, 2109857, 40000, 1000, 31
POLICIES = [ReadPolicy(q, 0x900, True, "both", req) for q in (0, 20, 25, 30) for req in (0, 0x400)] + [ReadPolicy(q, 0x900, False) for q in (0, 20, 25, 30)]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def region_list(n_genes=0):
    fai = core.read_fai(REF)
    genes = {h: nkmer.read_miniprot_gff(p)[0] for h, p in GFF.items()}
    ok = None
    for g in genes.values():
        ids = set(g.gene_id[~g.gene_id.duplicated(keep=False)])
        ok = ids if ok is None else ok & ids
    drop = set()
    for g in genes.values():
        g = g[g.gene_id.isin(ok)]
        _k, tab, _r = nkmer.filter_control_intervals([(r.contig, r.start0, r.end, r.gene_id) for r in g.itertuples()], None, {"mask": (MASK, 0)})
        drop |= set(tab[~tab.kept].label)
    g = genes["Gar"]
    g = g[g.gene_id.isin(ok - drop)].sort_values(["contig", "start0"])
    if n_genes and len(g) > n_genes:
        g = g.iloc[np.linspace(0, len(g) - 1, n_genes).round().astype(int)]
    ctrl = [(r.contig, int(r.start0), int(r.end), r.gene_id) for r in g.itertuples()]
    lengths = {c: v[0] for c, v in fai.items()}
    regs = nkmer.merge_regions([("C_gar_LG14", A0 - PAD_ARRAY, A1 + PAD_ARRAY)] + [(c, s - PAD_GENE, e + PAD_GENE) for c, s, e, _l in ctrl],
                               0, lengths, list(fai))
    return regs, ctrl, fai


def words_in_regions(ks, regs, fai):
    """bool per word: found in the sequence of the regions. For this panel that means wholly inside the slice: the array words have
    genome count = array count and the control words genome count 1 (W25 screen on the Gar haplotype)."""
    order = np.argsort(ks)
    s = ks[order]
    inside = np.zeros(ks.size, bool)
    for c, a, b in regs:
        km = np.unique(core.kmers_of(core.fetch(REF, fai, c, a, b), K)[0])
        i = np.minimum(np.searchsorted(s, km), s.size - 1)
        inside[order[i[s[i] == km]]] = True
    return inside


def source(fish, regs, unmapped, allow_wsl=False, keep=True):
    cram = os.path.join(CRAM_DIR, [f for f in os.listdir(CRAM_DIR) if f.startswith(fish + "_") and f.endswith(".cram")][0])
    tag = "regions+unmapped" if unmapped else "regions"
    return nkmer.CramSource(cram, reference=REF, sample=fish, policy=ReadPolicy(), mode="regions", regions=regs, include_unmapped=unmapped,
                            allow_wsl=allow_wsl, keep_slice=os.path.join(OUT, f"slice_{fish}_{tag.replace('+', '_')}.sam.gz") if keep else None,
                            regions_bed=os.path.join(OUT, "regions_parity.bed"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "extract", "parity"])
    ap.add_argument("--fish", default="")
    ap.add_argument("--genes", type=int, default=300, help="number of BUSCO control genes in the region list (0 = all)")
    ap.add_argument("--go", action="store_true", help="execution step: allows the WSL samtools pipeline")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    regs, ctrl, fai = region_list(a.genes)
    genome = sum(v[0] for v in fai.values())
    if a.cmd == "plan":
        rows = []
        for fish in FISH:
            meta = json.load(open(os.path.join(BIG, "runs", fish, "RUN_META.json")))
            s = source(fish, regs, True)
            d = s.dry_run(write_bed=True)
            e = nkmer.expected_slice(regs, meta["bases"] / genome, meta["bases"] / meta["records"], meta["unmapped"], genome,
                                     meta["cram_bytes"], meta["records"])
            rows.append(dict(fish=fish, index_present=d["index_present"], **e))
            print(f"\n# {fish}: python code\\pilot\\fc07b_region_parity.py extract --fish {fish} --genes {a.genes} --go\n{d['launcher']}\n{d['command']}")
        print(f"\nregion list: {len(regs):,} regions, {sum(e - s for _c, s, e in regs):,} bp ({len(ctrl):,} BUSCO control genes + the miR-430 interval); BED {os.path.join(OUT, 'regions_parity.bed')}")
        T = pd.DataFrame(rows)
        T.to_csv(os.path.join(OUT, f"PLAN_expected_slice_{a.genes or 'all'}_genes.tsv"), sep="\t", index=False, lineterminator="\n")
        pd.set_option("display.width", 220)
        print(T.to_string(index=False))
        return
    P = W.load_panel()
    ks = core.kmers_from_strings(P.kmer.tolist(), K)
    if a.cmd == "extract":
        if not a.go:
            sys.exit("extract runs samtools under WSL: an execution step; pass --go (author's go: bounded CRAM streaming)")
        for unmapped in (True,):
            s = source(a.fish, regs, unmapped, allow_wsl=True)
            t0 = time.time()
            res = nkmer.scan_records(s, K, ks, POLICIES, cache_dir=REGION_CACHE, panel_version=PANEL_VERSION, threads=4, log=log)
            log(a.fish, s.read_source, "stream opened", res["stream_opened"], json.dumps(s.stats()), f"{time.time() - t0:.0f} s")
            json.dump(dict(stats=s.stats(), seconds=round(time.time() - t0, 1), command=s.command(), header=s.header_check),
                      open(os.path.join(OUT, f"EXTRACT_{a.fish}_{s.read_source.replace('+', '_')}.json"), "w"), indent=1)
        # the regions-only store is counted from the kept slice (no second access to the CRAM): unplaced records left out
        ss = nkmer.StoreSource(os.path.join(OUT, f"slice_{a.fish}_regions_unmapped.sam.gz"))
        placed = nkmer.ListSource([r for r in ss.records() if r[1] != "*"], ss.source_id + "|placed only", "regions", 0x900)
        nkmer.scan_records(placed, K, ks, POLICIES, cache_dir=REGION_CACHE, panel_version=PANEL_VERSION, threads=4, log=log)
        return
    # parity
    inside = words_in_regions(ks, regs, fai)
    cls = np.where(P.set == "control", "control", P["class"]).astype(object)
    log(f"words wholly inside the slice: {int(inside.sum()):,} of {ks.size:,}", pd.Series(cls[inside]).value_counts().to_dict())
    out = []
    for fish in FISH:
        meta = json.load(open(os.path.join(BIG, "runs", fish, "RUN_META.json")))
        full = {}
        for q in (0, 20, 25, 30):
            c, r = nkmer.count_reads(ks, K, lambda: (_ for _ in ()).throw(RuntimeError("STREAM OPENED")), cache_dir=FULL_CACHE,
                                     source_id=meta["source_id"], policy=ReadPolicy(q, 0x900, False), panel_version=PANEL_VERSION,
                                     read_source="full")
            full[(q, "excluded")] = c
            full[(q, "included")] = c + np.load(os.path.join(BIG, "runs", fish, f"counts_duponly_q{q}.npy"))
        slice_path = os.path.join(OUT, f"slice_{fish}_regions_unmapped.sam.gz")
        if not nkmer.store_manifest(slice_path):
            log(fish, "no region slice yet: run the extract step first (execution step)")
            continue
        ss = nkmer.StoreSource(slice_path)
        ids = {"regions+unmapped": json.load(open(os.path.join(OUT, f"EXTRACT_{fish}_regions_unmapped.json")))["stats"], "regions": None}
        src_ru = source(fish, regs, True, keep=False).source_id
        src_r = ss.source_id + "|placed only"
        for q in (0, 20, 25, 30):
            for dup in ("included", "excluded"):
                pol = ReadPolicy(q, 0x900, dup == "included")
                reg = {}
                for mode, sid in (("regions+unmapped", src_ru), ("regions", src_r)):
                    c, r = nkmer.count_reads(ks, K, lambda: (_ for _ in ()).throw(RuntimeError("region store incomplete")), cache_dir=REGION_CACHE,
                                             source_id=sid, policy=pol, panel_version=PANEL_VERSION, read_source=mode)
                    reg[mode] = c
                f = full[(q, dup)].astype(float)

                def est(c):
                    cc, _n = nkmer.censor_outside_slice(c, inside)
                    use = np.isfinite(cc)
                    r_ = W.w25_row(P[use], cc[use], fish)
                    return {k_: r_[k_] for k_ in ("ratio_junction", "ratio_hairpin", "ratio_spacer", "hairpins_junction", "units_spacer", "control_depth")}
                par = nkmer.region_parity(cls[inside], f[inside], reg["regions"][inside], reg["regions+unmapped"][inside], estimator=None, sample=fish)
                e_full = est(f)
                for mode in ("regions", "regions+unmapped"):
                    e = est(reg[mode].astype(float))
                    for name, v in e_full.items():
                        par = pd.concat([par, pd.DataFrame([dict(sample=fish, read_source=mode, row_type="estimate", name=name, full_decode=v, region_mode=e[name],
                                                                 relative_change=round((e[name] - v) / v, 6) if v else np.nan)])], ignore_index=True)
                par["policy"] = f"minQ={q}|duplicates {dup}"
                par["n_words_censored_outside_slice"] = int((~inside).sum())
                out.append(par)
    if out:
        T = pd.concat(out, ignore_index=True)
        S = nkmer.Settings()
        for (smp, pol, mode), g in T.groupby(["sample", "policy", "read_source"]):
            wc, es = g[g.row_type == "word_class"], g[g.row_type == "estimate"]
            ok = bool((wc.share_recovered >= S.parity_min_recovered).all() and (es.relative_change.abs() < S.parity_max_estimate_change).all())
            T.loc[g.index, "verdict_proposed_criterion"] = "PASS_PROPOSED_CRITERION" if ok else "PREVIEW_ONLY (full decode stays the mode of record)"
        T.to_csv(os.path.join(OUT, "REGION_PARITY_three_fish.tsv"), sep="\t", index=False, lineterminator="\n")
        print(T[T.policy == "minQ=0|duplicates included"].to_string(index=False))


if __name__ == "__main__":
    main()
