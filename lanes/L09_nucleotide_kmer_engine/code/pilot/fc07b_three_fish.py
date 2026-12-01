"""Round F-C07b, work items H and I: regression and dosage layer on the three pilot fish WITHOUT new read counting.

  python fc07b_three_fish.py regress   H: the per-fish cache stores of lane L16 (3 fish x 4 base-quality policies) are answered by the
                                       changed engine (count_reads, stream.scan_records, the CramSource adapter) without opening a
                                       stream; counts equal the pilot's arrays; the W25 table columns are reproduced through
                                       w25_formula.py; the engine's frozen-panel estimator equals the W25 ratios.
  python fc07b_three_fish.py dosage    I: the engine's frozen-panel dosage (gate.fish_report) for miR-430 on the three fish, every
                                       read policy, the available control sets side by side, both zero rules, NEG- rows, GC models,
                                       beside the historical estimates; the historical W25 depth estimate reproduced from the
                                       region reads of 2026-11-26 (request R04) and the K6-type depth estimate on the same reads.
Reads: the pilot's cache stores and count arrays (read only), the historical region-read tables of W25 (read only). No CRAM is opened,
no WSL, nothing is counted in reads that were not already extracted. Outputs: OUT (small tables).
"""
from __future__ import annotations

import gzip
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(HERE))
L16 = r"F:\data\_WL_GFC_SD_closure_2026-11-29\L16_kmer_three_fish_pilot\code"
sys.path.insert(0, L16)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import nkmer  # noqa: E402
from nkmer import core, gate  # noqa: E402
from nkmer.bamio import RecText  # noqa: E402
from nkmer.readers import ReadPolicy  # noqa: E402
import w25_formula as W  # noqa: E402  (lane L16 glue: the historical formula, checked there against the jellyfish dumps)

BIG = r"D:\_WL_kmer_three_fish_pilot_2026-11-29"
CACHE = os.path.join(BIG, "cache")
OUT = r"D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\F-C07b_2026-11-30"
PANEL_VERSION = "W25_final_panel_2026-11-27|31936_panel+365289_control|k31"
FISH = ["CGA315", "CGA248", "CGA310"]
QS = [0, 20, 25, 30]
K = 31
REF_GAR_V10 = r"F:\data\fClaHyb_func_annotation_v1.0\fClaHyb_Gar\fClaHyb_Gar_genome\fClaHyb_Gar_LG.fa"
CRAM_DIR = r"D:\fClaHyb_fish_full_cram_2026-11-15"
HIST_KMER = r"F:\data\manuscript_ready\_worklines_2026-11-26\W25_miR430_blocks\RESULTS\MIR430_COPY_NUMBER_kmer_30fish.tsv"
HIST_DEPTH = r"F:\data\manuscript_ready\_worklines_2026-11-26\W25_miR430_blocks\RESULTS\MIR430_COPY_NUMBER_30fish.tsv"
ARRAY_KMERS = r"D:\worklines_2026-11-26\W25_miR430_seed_test\kmer\array_kmers.tsv"
READS = r"D:\worklines_2026-11-26\W25_miR430_seed_test\reads"
GFF = {h: rf"F:\data\Siluriformes_comparative_v1.0\_synteny_geneanchor_miniprot\REDO_2026_final_frames\bed\fClaHyb_{h}_LG.busco_miniprot.gff" for h in ("Gar", "Mac")}
MASK_V102 = r"D:\fClaHyb_v1.0.2_2026-11-29\MASK_INTERVALS_v1.0.2.bed"
FILE_REGISTRY = r"F:\data\_FILE_REGISTRY\FILES.tsv"
A0, A1, S0, S1, W0, W1 = 1442992, 2109857, 1938869, 2052001, 1400000, 2150000          # W25 copy_number.py
UNITS = {"hairpin": (924, "hairpin"), "junction": (924, "hairpin"), "spacer": (348, "unit")}
# fix round F-C07c: the reference binding of the pilot rows. The W25 panel, its controls and the CRAMs are on the Gar v1.0
# frame (not the assembly of record v1.0.2): the binding is to that file, and every row says so.
SHA_GAR_V10 = "955bdf7a4a4b7711ddab606f29b78cb9739beb242c0d02bb6dd40c097ca72026"     # sha256 of REF_GAR_V10 (file_fingerprints.json)
ASSEMBLY_LABEL = "fClaHyb_Gar v1.0 frame (W25 historical panel + CRAMs); NOT the assembly of record v1.0.2"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def never():
    raise RuntimeError("READ STREAM OPENED")


class NeverSource:
    read_source = "full"

    def __init__(self, source_id):
        self.source_id = source_id

    def records(self):
        raise RuntimeError("READ STREAM OPENED")


def load():
    P = W.load_panel()
    ks = core.kmers_from_strings(P.kmer.tolist(), K)
    return P, ks


def fish_counts(fish, P, ks):
    """{(q, 'excluded' | 'included' | 'duplicates_only'): counts aligned to P}: non-duplicate from the cache store through the engine,
    duplicates-only from the pilot's arrays (the pilot counted them outside the cache: ReadPolicy had no require flag then)."""
    meta = json.load(open(os.path.join(BIG, "runs", fish, "RUN_META.json")))
    out = {}
    for q in QS:
        c, rep = nkmer.count_reads(ks, K, never, cache_dir=CACHE, source_id=meta["source_id"], policy=ReadPolicy(q, 0x900, False),
                                   panel_version=PANEL_VERSION, read_source="full")      # L16 stores = full decode
        assert rep.n_counted == 0
        d = np.load(os.path.join(BIG, "runs", fish, f"counts_duponly_q{q}.npy"))
        out[(q, "excluded")], out[(q, "duplicates_only")], out[(q, "included")] = c, d, c + d
    return meta, out


def cmd_regress():
    os.makedirs(OUT, exist_ok=True)
    P, ks = load()
    gc_engine = core.gc_count(ks, K)
    log("GC class of the engine (GC count of the word) equal to the W25 class round(gc x 31) for", int((gc_engine == P.gcb.to_numpy()).sum()), "of", len(P), "words")
    H = pd.read_csv(HIST_KMER, sep="\t", comment="#").set_index("sample")
    rows, cols_checked = [], 0
    for fish in FISH:
        meta = json.load(open(os.path.join(BIG, "runs", fish, "RUN_META.json")))
        src = meta["source_id"]
        cram = [f for f in os.listdir(CRAM_DIR) if f.startswith(fish + "_") and f.endswith(".cram")][0]
        pilot_tab = pd.read_csv(os.path.join(BIG, "runs", fish, "W25_formula_per_policy.tsv"), sep="\t")
        for q in QS:
            pol = ReadPolicy(q, 0x900, False)
            want = np.load(os.path.join(BIG, "runs", fish, f"counts_nondup_q{q}.npy"))
            t0 = time.time()
            c1, r1 = nkmer.count_reads(ks, K, never, cache_dir=CACHE, source_id=src, policy=pol, panel_version=PANEL_VERSION, read_source="full")
            res = nkmer.scan_records(NeverSource(src), K, ks, [pol], cache_dir=CACHE, panel_version=PANEL_VERSION)
            cs = nkmer.CramSource(os.path.join(CRAM_DIR, cram), reference=REF_GAR_V10, sample=fish, policy=pol, source_id=src,
                                  stream_factory=never, header_factory=never, expected_records=meta["records"])
            c3, r3 = nkmer.count_reads(ks, K, cs, cache_dir=CACHE, panel_version=PANEL_VERSION)
            sec = time.time() - t0
            other = []
            for label, p2, pv in (("duplicates kept (never stored)", ReadPolicy(q, 0x900, True), PANEL_VERSION),
                                  ("duplicates only (never stored)", ReadPolicy(q, 0x900, True, "both", 0x400), PANEL_VERSION),
                                  ("other panel version", pol, "other_panel")):
                try:
                    nkmer.count_reads(ks, K, never, cache_dir=CACHE, source_id=src, policy=p2, panel_version=pv, read_source="full")
                    other.append(label + ": ANSWERED FROM THE STORE (wrong)")
                except RuntimeError:
                    other.append(label + ": not answered, the stream would be opened")
            rows.append(dict(fish=fish, min_base_quality=q, n_words=int(ks.size), counted_now_count_reads=r1.n_counted,
                             counted_now_scan_records=res["reports"][pol].n_counted, stream_opened_scan_records=res["stream_opened"],
                             counted_now_CramSource=r3.n_counted, words_equal_to_pilot_array=int((c1 == want).sum()),
                             scan_equal=bool((res["counts"][pol] == want).all()), cram_adapter_equal=bool((c3 == want).all()),
                             sum_counts=int(c1.sum()), seconds_three_lookups=round(sec, 2), other_identities=" | ".join(other)))
            # W25 table through w25_formula.py, both duplicate policies, against the pilot's table (every column)
            d = np.load(os.path.join(BIG, "runs", fish, f"counts_duponly_q{q}.npy"))
            for dup, c in (("excluded", c1), ("included", c1 + d)):
                r = W.w25_row(P, c.astype(float), fish)
                old = pilot_tab[(pilot_tab.min_base_quality == q) & (pilot_tab.duplicates == dup)].iloc[0]
                for col, v in r.items():
                    if col == "sample":
                        continue
                    cols_checked += 1
                    assert np.isclose(float(v), float(old[col]), rtol=0, atol=1e-9), (fish, q, dup, col, v, old[col])
                if q == 0 and dup == "included":                 # the original policy against the historical 30-fish table
                    for col in H.columns:
                        cols_checked += 1
                        assert np.isclose(float(r[col]), float(H.loc[fish, col]), rtol=0, atol=1e-9), (fish, col, r[col], H.loc[fish, col])
                # the engine's frozen-panel estimator (ratio of sums, class trimmed mean, zeros kept) = the W25 ratios
                pn = P[P.set == "panel"]
                ct = (P.set == "control").to_numpy()
                words = pd.DataFrame(dict(kmer_int=ks[~ct], word_class=pn["class"].to_numpy(), multiplicity=pn.array_count.to_numpy(),
                                          gc_count=pn.gcb.to_numpy()))
                e = nkmer.panel_dosage(words, c[~ct].astype(float), {"W25": (P.gcb.to_numpy()[ct], c[ct].astype(float))}, K, units=UNITS)[0]
                e = e[e.estimator == "ratio_of_sums"].set_index("target")
                for cl in ("hairpin", "junction", "spacer"):
                    cols_checked += 3
                    assert round(float(e.loc[cl, "ratio"]), 3) == r[f"ratio_{cl}"], (fish, q, dup, cl)
                    key = ("units_" if cl == "spacer" else "hairpins_") + cl
                    assert int(round(float(e.loc[cl, "estimate"]))) == r[key], (fish, q, dup, cl)
                    assert e.loc[cl, "control_zero_rule"] == "zeros_kept"
        log(fish, "done")
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "H_REGRESSION_cached_stores_2026-11-30.tsv"), sep="\t", index=False, lineterminator="\n")
    pd.set_option("display.width", 250)
    print(T.drop(columns=["other_identities"]).to_string(index=False))
    print(T.other_identities.iloc[0])
    ok = bool((T.counted_now_count_reads == 0).all() and (T.counted_now_scan_records == 0).all() and (T.counted_now_CramSource == 0).all()
              and (~T.stream_opened_scan_records).all() and (T.words_equal_to_pilot_array == T.n_words).all() and T.scan_equal.all()
              and T.cram_adapter_equal.all() and not T.other_identities.str.contains("wrong").any())
    print(f"H: {len(T)} stores (3 fish x 4 policies); every count equal: {ok}; W25 / engine table values compared and equal: {cols_checked}")
    print("H REGRESSION", "PASS" if ok else "FAIL")


# ------------------------------------------------------------------------------------------------ item I

def busco_gene_subset(P, ks):
    """Control words of the W25 set that lie inside the gene interval of a BUSCO protein aligned once in BOTH haplotypes (miniprot),
    genes overlapping the v1.0.2 masked intervals dropped. Returns (bool mask over the control words, gene id per kept word, record)."""
    cache = os.path.join(OUT, "W25_controls_inside_BUSCO_miniprot_genes.npz")
    ct = (P.set == "control").to_numpy()
    ck = ks[ct]
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return z["inside"], z["gene"], json.loads(str(z["record"]))
    genes = {h: nkmer.read_miniprot_gff(p)[0] for h, p in GFF.items()}
    ok = None
    for h, g in genes.items():
        ids = set(g.gene_id[~g.gene_id.duplicated(keep=False)])
        ok = ids if ok is None else ok & ids
    fai = core.read_fai(REF_GAR_V10)
    lengths = {c: v[0] for c, v in fai.items()}
    drop = set()
    rec = {}
    for h, g in genes.items():
        g = g[g.gene_id.isin(ok)]
        iv = [(r.contig, r.start0, r.end, r.gene_id) for r in g.itertuples()]
        assert iv, f"no BUSCO gene once in both haplotypes found for {h}"
        _k, tab, rec[h] = nkmer.filter_control_intervals(iv, None, {"v1.0.2_masked_intervals": (MASK_V102, 0)})
        drop |= set(tab[~tab.kept].label)
    order = np.argsort(ck)
    cs = ck[order]
    inside = np.zeros(ck.size, bool)
    gene = np.full(ck.size, "", object)
    g = genes["Gar"]
    g = g[g.gene_id.isin(ok - drop)]
    for r in g.itertuples():
        km = np.unique(core.kmers_of(core.fetch(REF_GAR_V10, fai, r.contig, r.start0, r.end), K)[0])
        i = np.minimum(np.searchsorted(cs, km), cs.size - 1)
        hit = order[i[cs[i] == km]]
        inside[hit] = True
        gene[hit] = r.gene_id
    record = dict(n_genes_once_in_both=len(ok), n_genes_in_masked_intervals=len(drop), n_genes_used=len(ok - drop),
                  gene_interval_bp=int((g.end - g.start0).sum()), n_control_words=int(ck.size), n_inside=int(inside.sum()),
                  n_genes_with_a_control_word=int(len(set(gene[inside]))), filters=rec, contig_lengths_checked=len(lengths))
    np.savez_compressed(cache, inside=inside, gene=gene, record=json.dumps(record))
    return inside, gene, record


def platform_of(fish):
    """Platform of the cohort reads from the file registry (never from an old script)."""
    try:
        f = pd.read_csv(FILE_REGISTRY, sep="\t", encoding="utf-8-sig", dtype=str).fillna("")
        hit = f[f.name.str.startswith(fish + "_") & f.name.str.endswith(".cram")]
        return (hit.data_type.iloc[0] + " (file registry FILES.tsv, column data_type)") if len(hit) else "not in the file registry"
    except Exception as e:  # pragma: no cover
        return f"file registry not readable: {e}"


def depth_from_region_reads(fish):
    """The W25 region reads of 2026-11-26 (C_gar_LG14:1400000-2150000, samtools view -F 0x900; flag, pos, MAPQ, seq, qual; no CIGAR):
    (a) the historical depth estimate, exactly (reads by midpoint; genome depth from idxstats; flank depth);
    (b) the engine's K6-type estimate with the flank windows as control set (the only single-copy sequence in that slice)."""
    f = [x for x in os.listdir(READS) if x.startswith(fish + "_") and x.endswith(".region_reads_q.tsv.gz")][0]
    ix = pd.read_csv(os.path.join(READS, f.replace(".region_reads_q.tsv.gz", ".idxstats.tsv")), sep="\t", header=None, names=["sq", "len", "mapped", "unmapped"])
    n = dict(rest=0, stretch=0, flank=0)
    lens, recs = [], []
    with gzip.open(os.path.join(READS, f), "rb") as fh:
        for ln in fh:
            flag, pos, mq, s, q = ln.rstrip(b"\n").split(b"\t")
            pos = int(pos) - 1
            mid = pos + len(s) // 2
            lens.append(len(s))
            if S0 <= mid < S1:
                n["stretch"] += 1
            elif A0 <= mid < A1:
                n["rest"] += 1
            elif W0 <= mid < W1:
                n["flank"] += 1
            recs.append(RecText((int(flag), "C_gar_LG14", pos, int(mq), (("M", len(s)),), s, q, b"")))
    Lr = float(np.mean(lens))
    bp = dict(rest=(A1 - A0) - (S1 - S0), stretch=S1 - S0, flank=(A0 - W0) + (W1 - A1))
    reg = nkmer.w25_depth_regression(n, bp, dict(rest=757, stretch=167), Lr, int(ix.mapped.sum()), int(ix.len.sum()), flank_segment="flank")
    # 209 flank windows only: the minimum of control windows per GC class is lowered from the PROPOSAL default 20 to 5 for
    # this small slice (named here and in the output column control_centre)
    S = nkmer.Settings(depth_min_controls_per_class=5)
    ctrl = [("C_gar_LG14", s, s + 200, f"flank_{s}") for s in list(range(W0 + 400, A0 - 20400, 200)) + list(range(A1 + 20200, W1 - 400, 200))]
    iv = nkmer.DepthIntervals([("MIR430_array_W25_interval", "C_gar_LG14", A0, A1, 924, "hairpin")], ctrl, REF_GAR_V10, settings=S,
                              control_set_name="W25_flank_windows_of_the_region_slice", cache_dir=OUT)
    acc = nkmer.DepthAccumulator(iv, source_id=f"W25 region reads|{f}", read_source="regions")
    nkmer.scan_records(nkmer.ListSource(recs, acc.identity["source_id"], "regions", 0x900), observers=[acc])
    est, _wt, diag = nkmer.estimate_depth(acc, sample=fish, approved_reference_sha256=SHA_GAR_V10, assembly_version=ASSEMBLY_LABEL)
    return reg, est, diag, len(recs), Lr


def cmd_dosage():
    os.makedirs(OUT, exist_ok=True)
    P, ks = load()
    ct = (P.set == "control").to_numpy()
    pn = P[P.set == "panel"]
    ak = pd.read_csv(ARRAY_KMERS, sep="\t").set_index("kmer").first_pos0_in_array
    words = pd.DataFrame(dict(kmer_int=ks[~ct], word_class=pn["class"].to_numpy(), multiplicity=pn.array_count.to_numpy(),
                              gc_count=pn.gcb.to_numpy(), pos0=ak.reindex(pn.kmer).to_numpy()))
    assert words.pos0.notna().all()
    words["pos0"] = words.pos0.astype(np.int64)
    cgc = P.gcb.to_numpy()[ct]
    t0 = time.time()
    inside, gene, rec = busco_gene_subset(P, ks)
    log("BUSCO-gene subset of the counted controls:", json.dumps({k_: v for k_, v in rec.items() if k_ != "filters"}), f"({time.time() - t0:.0f} s)")
    json.dump(rec, open(os.path.join(OUT, "I_control_set_BUSCO_gene_subset_record.json"), "w"), indent=1)
    sup_gc = pd.DataFrame(dict(gc_class=np.arange(32), W25_genome_unique_words=np.bincount(cgc, minlength=32),
                               W25_controls_inside_BUSCO_miniprot_genes=np.bincount(cgc[inside], minlength=32)))
    for cl in ("hairpin", "junction", "spacer"):
        s = (words.word_class == cl).to_numpy()
        sup_gc[f"mir430_{cl}_words"] = np.bincount(words.gc_count.to_numpy()[s], minlength=32)
        sup_gc[f"mir430_{cl}_weight"] = np.bincount(words.gc_count.to_numpy()[s], weights=words.multiplicity.to_numpy()[s], minlength=32).astype(int)
    sup_gc.to_csv(os.path.join(OUT, "I_GC_class_counts_control_sets_vs_miR430_words.tsv"), sep="\t", index=False, lineterminator="\n")
    Hk = pd.read_csv(HIST_KMER, sep="\t", comment="#").set_index("sample")
    Hd = pd.read_csv(HIST_DEPTH, sep="\t", comment="#").set_index("sample")
    fai = core.read_fai(REF_GAR_V10)
    genome_bp = sum(v[0] for v in fai.values())
    all_est, all_side, all_neg, all_diag, all_gate, all_models, all_depth, surv, hist_rows, kd_rows = [], [], [], [], [], [], [], [], [], []
    for fish in FISH:
        t0 = time.time()
        meta, C = fish_counts(fish, P, ks)
        plat = platform_of(fish)
        neg_dir = os.path.join(BIG, "runs", fish + "_NEG")
        reg, dest, ddiag, n_region_reads, Lr = depth_from_region_reads(fish)
        dest["platform"] = plat
        all_depth.append(dest)
        for q in QS:
            for dup in ("included", "excluded"):
                c = C[(q, dup)].astype(float)
                pol = f"minQ={q}|drop=0x900|duplicates {dup}"
                absent = None
                if os.path.exists(neg_dir):
                    absent = np.load(os.path.join(neg_dir, f"counts_nondup_q{q}.npy")).astype(float)
                    if dup == "included":
                        absent = absent + np.load(os.path.join(neg_dir, f"counts_duponly_q{q}.npy"))
                sets = {"W25_genome_unique_words": (cgc, c[ct]),
                        "W25_controls_inside_BUSCO_miniprot_genes": (cgc[inside], c[ct][inside], gene[inside])}
                original = q == 0 and dup == "included"
                r = gate.fish_report(fish, words, c[~ct], sets, K, UNITS, read_source="full", policy=pol, absent_counts=absent,
                                     n_boot=100 if original else 0, panel_version=PANEL_VERSION, platform=plat,
                                     panel_reference_sha256=SHA_GAR_V10, approved_reference_sha256=SHA_GAR_V10,
                                     assembly_version=ASSEMBLY_LABEL,
                                     unavailable_control_sets={"BUSCO_miniprot_both_haplotypes (CDS words)":
                                                               "its words are not in the cached stores (no new read counting in this round); "
                                                               "the subset of the counted controls inside the same genes stands in"})
                all_est.append(r["estimates"])
                s = r["side_by_side"]
                s.insert(1, "policy", pol)
                all_side.append(s)
                all_neg.append(r["neg"])
                if original:
                    all_diag.append(r["diagnostics"])
                    r["support"].insert(0, "sample", fish)
                    r["support"].to_csv(os.path.join(OUT, f"I_GC_class_support_{fish}.tsv"), sep="\t", index=False, lineterminator="\n")
                    # the swappable normalisation step: every GC model on the same counts (control centre named in each row)
                    for model in nkmer.GC_MODELS:
                        e = nkmer.panel_dosage(words, c[~ct], sets, K, UNITS, fish, gc_model=model, read_source="full", policy=pol,
                                               panel_reference_sha256=SHA_GAR_V10, approved_reference_sha256=SHA_GAR_V10,
                                               assembly_version=ASSEMBLY_LABEL)[0]
                        all_models.append(e)
                    # the control ledger of this production call
                    led = r["ledger"]
                    ev = lambda n: os.path.join(OUT, n)  # noqa: E731   evidence paths of the RUN controls
                    led.run("C09", ev("I_miR430_estimates_three_fish_2026-11-30.tsv") + " (policy column)", "duplicates included / excluded / duplicates only, same stream for target and control words")
                    led.run("C10", ev("I_miR430_estimates_three_fish_2026-11-30.tsv") + " (policy column)", "minQ 0 / 20 / 25 / 30")
                    led.run("C11", ev("I_miR430_depth_K6_region_reads.tsv"), "MAPQ 0 included / excluded / >= 20 on the W25 region reads")
                    led.run("C12", ev("I_miR430_kmer_vs_depth.tsv"), "per fish, same unit (924 assembled hairpins)")
                    led.not_tested("C13", "no region-mode store of these fish exists: the region extraction is an execution step under WSL (prepared, three commands in the receipt)")
                    # fix round F-C07c (review D2): a fixture result is TESTED, never RUN for a real fish
                    led.not_tested("C14", "fixture only: synthetic spikes TESTED in code\\tests\\test_fc07b_depth.py and test_nkmer.py; no spiked reads were counted in this fish's stream")
                    for cid in ("C15", "C16", "C17"):
                        led.not_tested(cid, "the frozen W25 panel is one array interval per word class: it has no copy-by-marker incidence to leave copies out of; "
                                            "runs on the discover() catalogue of the rebuilt panel")
                    # review D2: the W25 word set has no exclusion mask: the control is not done for that set
                    led.not_tested("C18", "the W25 genome-unique word set (one of the two control sets of this call) carries NO recorded exclusion mask (historical set, unchanged); "
                                          "only the BUSCO-gene subset records the v1.0.2 masked intervals (" + ev("I_control_set_BUSCO_gene_subset_record.json") + ")")
                    led.not_tested("C19", "no long reads exist for the cohort fish (F1 long reads only: separate execution step, prepared)")
                    gt, _fails = gate.gate_table(led)          # the verdicts as a table; a failed gate is written, never hidden
                    gt["policy"] = pol
                    all_gate.append(gt)
                    cd = float(r["estimates"].control_depth_global.iloc[0])
                    sv = nkmer.kmer_survival(cd, meta["bases"], genome_bp, meta["bases"] / meta["records"], K)
                    surv.append(dict(sample=fish, records=meta["records"], bases=meta["bases"], read_length_mean=round(meta["bases"] / meta["records"], 2),
                                     duplicate_share=round(meta["duplicates"] / meta["records"], 4), unmapped_share=round(meta["unmapped"] / meta["records"], 4),
                                     genome_bp=genome_bp, control_set="W25_genome_unique_words", **{k_: round(v, 4) for k_, v in sv.items()},
                                     share_zero_controls=round(float((c[ct] == 0).mean()), 4), platform=plat))
                    e0 = r["estimates"]
                    km = e0[(e0.control_set == "W25_genome_unique_words") & (e0.target == "junction")].copy()
                    km["target"] = "MIR430_array_W25_interval"
                    long, comp = nkmer.kmer_depth_table(km, dest, pairs=[("ratio_of_sums", "K6_depth_coverage", m) for m in dest.mapq_policy])
                    kd_rows.append(comp)
        hist_rows.append(dict(sample=fish, historical_kmer_hairpins_junction_zeros_kept=Hk.loc[fish, "hairpins_junction"],
                              historical_kmer_hairpins_junction_zeros_excluded=Hk.loc[fish, "hairpins_junction_present_controls"],
                              historical_kmer_hairpins_hairpin=Hk.loc[fish, "hairpins_hairpin"], historical_kmer_units_spacer=Hk.loc[fish, "units_spacer"],
                              historical_depth_copies_vs_genome=Hd.loc[fish, "copies_depth_vs_genome"],
                              historical_depth_copies_vs_flanks=Hd.loc[fish, "copies_depth_vs_flanks"], historical_seed_reads=Hd.loc[fish, "copies_seed_reads"],
                              regression_depth_vs_genome_engine=round(reg["copies_depth_vs_genome"]), regression_depth_vs_flanks_engine=round(reg["copies_depth_vs_flanks"]),
                              regression_genome_depth_engine=round(reg["genome_depth"], 2), historical_genome_depth=Hd.loc[fish, "genome_depth"],
                              region_reads=n_region_reads, read_length=round(Lr, 1)))
        log(fish, f"done in {time.time() - t0:.0f} s")
    kw = dict(sep="\t", index=False, lineterminator="\n")
    E = pd.concat(all_est, ignore_index=True)
    E.to_csv(os.path.join(OUT, "I_miR430_estimates_three_fish_2026-11-30.tsv"), **kw)
    pd.concat(all_side, ignore_index=True).to_csv(os.path.join(OUT, "I_miR430_control_sets_side_by_side.tsv"), **kw)
    NEG = pd.concat(all_neg, ignore_index=True)
    NEG.to_csv(os.path.join(OUT, "I_miR430_NEG_rows.tsv"), **kw)
    pd.concat(all_diag, ignore_index=True).to_csv(os.path.join(OUT, "I_normalisation_diagnostics_control_depth_by_GC_class.tsv"), **kw)
    G = pd.concat(all_gate, ignore_index=True)
    G.to_csv(os.path.join(OUT, "I_control_gate_per_fish.tsv"), **kw)
    M = pd.concat(all_models, ignore_index=True)
    M.to_csv(os.path.join(OUT, "I_miR430_GC_models_side_by_side.tsv"), **kw)
    D = pd.concat(all_depth, ignore_index=True)
    D.to_csv(os.path.join(OUT, "I_miR430_depth_K6_region_reads.tsv"), **kw)
    KD = pd.concat(kd_rows, ignore_index=True)
    KD.to_csv(os.path.join(OUT, "I_miR430_kmer_vs_depth.tsv"), **kw)
    SV = pd.DataFrame(surv)
    SV.to_csv(os.path.join(OUT, "I_per_fish_survival_and_zero_share.tsv"), **kw)
    Hh = pd.DataFrame(hist_rows)
    Hh.to_csv(os.path.join(OUT, "I_historical_beside_engine.tsv"), **kw)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    orig = E[(E.policy == "minQ=0|drop=0x900|duplicates included")]
    show = orig.pivot_table(index=["sample", "target", "unit", "estimator"], columns="control_set", values=["estimate", "estimate_zeros_excluded"]).round(1)
    print("\n== engine frozen-panel estimates, ORIGINAL policy (minQ 0, duplicates included), both control sets, both zero rules")
    print(show.to_string())
    b = orig[orig.estimator == "ratio_of_sums"][["sample", "target", "control_set", "estimate", "boot_lo", "boot_hi", "bootstrap_unit", "word_ratio_q1", "word_ratio_q3",
                                                  "share_target_weight_in_unsupported_gc_classes", "qc_flags"]]
    print("\n== dispersion (ratio of sums)\n", b.round(3).to_string(index=False))
    print("\n== historical values beside the regression\n", Hh.to_string(index=False))
    pol = E[(E.estimator == "ratio_of_sums") & (E.target == "junction") & (E.control_set == "W25_genome_unique_words")]
    print("\n== hairpin equivalents (junction words, ratio of sums, zeros kept) per read policy\n",
          pol.pivot_table(index="policy", columns="sample", values="estimate").round(0).to_string())
    mm = M[(M.estimator == "ratio_of_sums") & (M.target == "junction")]
    print("\n== GC models / control centre (junction words, original policy)\n",
          mm.pivot_table(index=["gc_model", "control_set"], columns="sample", values="estimate").round(1).to_string())
    nn = NEG[(NEG.policy == "minQ=0|drop=0x900|duplicates included") & NEG.target.str.startswith(("NEG-control_split", "NEG-heldout"))]
    print("\n== NEG- control-to-control ratios (expected 1), original policy\n",
          nn.assign(kind=nn.target.str.slice(0, 17)).groupby(["sample", "control_set", "kind"]).estimate.agg(["count", "min", "max"]).round(3).to_string())
    ab = NEG[NEG.target == "NEG-absent_words"]
    if len(ab):
        print("\n== NEG-absent words\n", ab[["sample", "policy", "n_words", "n_words_seen", "share_words_seen", "sum_counts"]].to_string(index=False))
    print("\n== K6-type depth on the W25 region reads (flank windows as controls)\n",
          D[["sample", "mapq_policy", "estimate", "depth_ratio", "depth_ratio_no_gc", "boot_lo", "boot_hi", "n_control_windows", "n_target_windows", "n_target_windows_unnormalised", "qc_flags"]].round(3).to_string(index=False))
    print("\n== k-mer vs depth per fish\n", KD.round(3).to_string(index=False))
    print("\n== survival\n", SV.to_string(index=False))
    print("\n== gate\n", G.groupby(["sample", "gate_state"]).size().unstack(fill_value=0).to_string())
    print("\n== call gate per fish\n", G.groupby("sample").call_gate.first().to_string())
    print("\noutputs in", OUT)


def cmd_depth():
    """Only the depth part of `dosage` (the W25 region reads): K6-type estimates, the historical regression, k-mer vs depth."""
    E = pd.read_csv(os.path.join(OUT, "I_miR430_estimates_three_fish_2026-11-30.tsv"), sep="\t")
    Hd = pd.read_csv(HIST_DEPTH, sep="\t", comment="#").set_index("sample")
    D, KD, R = [], [], []
    for fish in FISH:
        reg, dest, ddiag, n, Lr = depth_from_region_reads(fish)
        dest["platform"] = platform_of(fish)
        D.append(dest)
        ddiag.to_csv(os.path.join(OUT, f"I_depth_normalisation_diagnostics_{fish}.tsv"), sep="\t", index=False, lineterminator="\n")
        km = E[(E["sample"] == fish) & (E.policy == "minQ=0|drop=0x900|duplicates included") & (E.target == "junction")].copy()
        km["target"] = "MIR430_array_W25_interval"
        km["estimator"] = km.estimator + "|" + km.control_set
        for ke in km.estimator.unique():
            _l, comp = nkmer.kmer_depth_table(km[km.estimator == ke], dest, pairs=[(ke, "K6_depth_coverage", m) for m in dest.mapq_policy])
            KD.append(comp)
        R.append(dict(sample=fish, region_reads=n, read_length=round(Lr, 1),
                      regression_copies_depth_vs_genome=round(reg["copies_depth_vs_genome"]), historical_copies_depth_vs_genome=Hd.loc[fish, "copies_depth_vs_genome"],
                      regression_copies_depth_vs_flanks=round(reg["copies_depth_vs_flanks"]), historical_copies_depth_vs_flanks=Hd.loc[fish, "copies_depth_vs_flanks"],
                      regression_genome_depth=round(reg["genome_depth"], 2), historical_genome_depth=Hd.loc[fish, "genome_depth"],
                      regression_flank_depth=round(reg["flank_depth"], 2), historical_flank_depth=Hd.loc[fish, "flank_depth"]))
    D, KD, R = pd.concat(D, ignore_index=True), pd.concat(KD, ignore_index=True), pd.DataFrame(R)
    kw = dict(sep="\t", index=False, lineterminator="\n")
    D.to_csv(os.path.join(OUT, "I_miR430_depth_K6_region_reads.tsv"), **kw)
    KD.to_csv(os.path.join(OUT, "I_miR430_kmer_vs_depth.tsv"), **kw)
    R.to_csv(os.path.join(OUT, "I_R04_depth_regression_vs_historical.tsv"), **kw)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(R.to_string(index=False))
    print("regression equal to the historical table:", bool((R.regression_copies_depth_vs_genome == R.historical_copies_depth_vs_genome).all()
                                                            and (R.regression_copies_depth_vs_flanks == R.historical_copies_depth_vs_flanks).all()))
    print(D[["sample", "mapq_policy", "estimate", "depth_ratio", "depth_ratio_no_gc", "boot_lo", "boot_hi", "n_control_windows", "n_target_windows",
             "n_target_windows_unnormalised", "window_ratio_q1", "window_ratio_q3", "qc_flags"]].round(3).to_string(index=False))
    print(KD.round(3).to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "depth":
        cmd_depth()
    elif cmd == "regress":
        cmd_regress()
    elif cmd == "dosage":
        cmd_dosage()
    else:
        print(__doc__)
