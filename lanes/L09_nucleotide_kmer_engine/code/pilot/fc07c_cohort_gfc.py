"""Part 2 of fix round F-C07c (2026-12-01): copy-number ESTIMATES of gene-cluster families in the cohort CRAMs, panels on
fClaHyb v1.0.2, full decode, one fish at a time. Lane glue around the engine (no engine logic here).

  python fc07c_cohort_gfc.py families          family list with the reason for each (RESULTS\\FAMILY_LIST_*.tsv); no compute
  python fc07c_cohort_gfc.py panels            reference side on v1.0.2: target tables (upper-case segments of the gene bodies),
                                               ONE union reference pass, discover() per family, frozen Gar panels, control sets,
                                               NEG- absent words, union word list (D:)
  python fc07c_cohort_gfc.py fishlist          the indexed CRAMs (disk + file registry)
  python fc07c_cohort_gfc.py count --fish F --go     WSL full decode of one fish (memory + WSL checks first)
  python fc07c_cohort_gfc.py estimate --fish F       fish_report per policy, gate table, regression checks
  python fc07c_cohort_gfc.py run --go [--max-fish N] one fish at a time: count + estimate; RESUME_STATE.md after every fish
  python fc07c_cohort_gfc.py report            long table, REPORT, PDF gallery

MAPQ intervals pass (change request of lane L34, 2026-12-01; PREPARED, needs the author's go): the same `count`, with
  --mapq-edges 1,10,20,30,60 --out-root <NEW folder>      groups per MAPQ interval (see fc07c_stream_count.py); a new
                                               root is REQUIRED: the cohort run folder is never written by this mode
  --read-source regions+unmapped --bed <BED>   region-first route (samtools view -M -L + '*'); also needs a new root
`--out-root R` on estimate: the 16 policy columns rebuilt from an interval store through its legacy_map (exact sums).
parity / bins / bed / run / status of the interval pass: fc07e_mapq_bins.py (same folder).
ADDITIONAL panels (coordinator request of 1 Dec, lane L41): `--panels-root <extended root>` on count / estimate = the merged
word list + roles built by `fc07e_mapq_bins.py extend` (fc07f_panel_extension.py). In the default mode and in the interval
mode alike it needs a NEW `--out-root`: a store indexed on another word list is refused (words_hash), never overwritten.

Words: "estimate", never "validated copy number". Reads: the C. gariepinus broodstock CRAMs (Gar v1.0 frame, Illumina).
"""
# ##########################################################################################################################
# MRB063 - METHOD UNDER REVIEW (verify pass of 12 Dec 2026, METHOD_REVIEW_BACKLOG.tsv): FAMILY MEMBERSHIP BY DESCRIPTION LABEL.
# FAMILIES (below) and cmd_families / the target-table builder select the copies of each cohort panel family by EQUALITY OF
# THE LiftOn DESCRIPTION TEXT (`t[t.fam == lab]`, e.g. "aerolysin-like"); NOT_INCLUDED drops a second label inside the same
# locus. This is a name-based grouping: it decides which copies are counted, so it can change every cohort dosage. The
# script is NOT rewritten and no cohort number is changed in this fix round; the package loader
# nkmer.membership.load_family_membership takes membership only from a registered id-keyed table (path + md5 + key columns).
# Outputs written with this rule: RESULTS\FAMILY_LIST_cohort_v102_2026-12-01.tsv, cohort_run_v102_2026-12-01\panels\
# targets_<family>.tsv and every panel / word list / per-fish estimate / cohort table built from them.
# ##########################################################################################################################
from __future__ import annotations

import warnings as _warnings
_MRB063 = ("family membership by description label: MRB063, method under review (fc07c_cohort_gfc.py selects cohort panel "
           "copies by equality of the LiftOn description text)")
_warnings.warn(_MRB063, UserWarning, stacklevel=1)
print("WARNING " + _MRB063, file=__import__("sys").stderr)

import argparse
import datetime
import glob
import json
import os
import re
import subprocess
import sys
import threading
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
from nkmer.cache import reference_counts  # noqa: E402
import w25_formula as W  # noqa: E402

LANE = r"F:\data\_WL_GFC_SD_closure_2026-11-29\L09_nucleotide_kmer_engine"
RESULTS = os.path.join(LANE, "RESULTS")
OUTD = r"D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\cohort_run_v102_2026-12-01"
PANELS = os.path.join(OUTD, "panels")
FISHD = os.path.join(OUTD, "fish")
CACHE = r"D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\cache"
REF102 = r"D:\fClaHyb_v1.0.2_2026-11-29\fClaHyb_v1.0.2_GarMac_LG.fa"
SHA102 = "38af451986484af928a2e85324e20c4b593330fcb138d913f3023cea8c9d8dd4"
ASSEMBLY = "fClaHyb v1.0.2 (GarMac; panels and controls screened on it; reads aligned to the Gar v1.0 frame, full decode)"
REF_GAR_V10 = r"F:\data\fClaHyb_func_annotation_v1.0\fClaHyb_Gar\fClaHyb_Gar_genome\fClaHyb_Gar_LG.fa"
REF_WSL = "/mnt/f/data/fClaHyb_func_annotation_v1.0/fClaHyb_Gar/fClaHyb_Gar_genome/fClaHyb_Gar_LG.fa"
CRAM_DIR = r"D:\fClaHyb_fish_full_cram_2026-11-15"
LIFTON = r"F:\data\manuscript_ready\_repetitive\analysis_k2p_method_check\work\lifton_members_final.tsv"
NEG_NPY = r"D:\_WL_kmer_three_fish_pilot_2026-11-29\NEG_random_31mers_absent_v1.0_Gar.npy"
BUSCO_SUBSET = r"D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\F-C07b_2026-11-30\W25_controls_inside_BUSCO_miniprot_genes.npz"
PILOT_RUNS = r"D:\_WL_kmer_three_fish_pilot_2026-11-29\runs"
HIST_KMER = r"F:\data\manuscript_ready\_worklines_2026-11-26\W25_miR430_blocks\RESULTS\MIR430_COPY_NUMBER_kmer_30fish.tsv"
FILE_REGISTRY = r"F:\data\_FILE_REGISTRY\FILES.tsv"
GLUE = "/mnt/f/data/_WL_GFC_SD_closure_2026-11-29/L09_nucleotide_kmer_engine/code/pilot/fc07c_stream_count.py"
WSL = ["wsl.exe", "-d", "Ubuntu-24.04", "-e", "bash", "-c"]
HAP = {"Gar": "C_gar_", "Mac": "C_mac_"}
K = 31
DATE = "2026-12-01"
QS = (0, 20)
LEGACY_GROUPS = ("N_lo", "N_hi", "D_lo", "D_hi")
DEFAULT_EDGES = "20"
COHORT_FISHD = FISHD          # the cohort run of 1 Dec: read-only for the MAPQ intervals pass
COHORT_PANELS = PANELS        # the L09 word list of the cohort run: never written; an extended root is another folder
_UNION_HASH = {}


def set_panels_root(root):
    """Word list + roles of this call = an EXTENDED panels root (fc07f_panel_extension.extend_root): the L09 list plus
    additional panels. The folder must be complete (UNION_words.npy, WORD_ROLES.pkl, PANELS_manifest.json with union_hash)."""
    global PANELS
    root = os.path.abspath(root)
    need = [f for f in ("UNION_words.npy", "WORD_ROLES.pkl", "PANELS_manifest.json") if not os.path.exists(os.path.join(root, f))]
    if need:
        sys.exit(f"REFUSED: --panels-root {root} is not a complete panels root (missing {', '.join(need)}); build it with "
                 "fc07e_mapq_bins.py extend")
    PANELS = root
    return PANELS


def extended_panels():
    return os.path.normcase(os.path.abspath(PANELS)) != os.path.normcase(os.path.abspath(COHORT_PANELS))


def union_hash():
    """words_hash of the current panels root (from its manifest; checked against the array by the count step itself,
    which hashes the list it loads and writes it in RUN_META.json)."""
    key = os.path.abspath(PANELS)
    if key not in _UNION_HASH:
        _UNION_HASH[key] = json.load(open(os.path.join(PANELS, "PANELS_manifest.json")))["union_hash"]
    return _UNION_HASH[key]


def load_roles():
    """Roles of every word of the current panels root: union_index, word_class, family, role, multiplicity, n_units ...;
    an extended root adds panel_set, panel_dir, n_classes_with_word, shared_with_classes."""
    return pd.read_pickle(os.path.join(PANELS, "WORD_ROLES.pkl"))


def set_out_root(root):
    """Per-fish folders of the MAPQ intervals pass live under <root>\\fish (panels stay in the cohort run folder).
    The cohort run folder itself is refused."""
    global FISHD
    root = os.path.abspath(root)
    if os.path.normcase(root) == os.path.normcase(os.path.abspath(OUTD)) or \
            os.path.normcase(os.path.join(root, "fish")) == os.path.normcase(os.path.abspath(COHORT_FISHD)):
        sys.exit(f"REFUSED: --out-root {root} is the cohort run folder; the MAPQ intervals pass needs a NEW folder")
    FISHD = os.path.join(root, "fish")
    return FISHD


def edges_tuple(text):
    return tuple(int(x) for x in str(text).split(",") if x.strip() != "")
PILOT_FISH = ["CGA315", "CGA248", "CGA310"]
MIN_FREE_MB = 3000

# family id, lifton family label, reason (why it is in the list), source of the coordinates
FAMILIES = [
    ("TRIM16_like_LG02_LG08", "ubiquitin-protein ligase trim16-like",
     "manuscript Fig. 3C (author 1 Dec: 'Internal organization of the TRIM-16 gene family cluster'); coordinator decision 36: the large locus Gar LG02 / Mac LG08, 45 / 41 trim16-like copies; W35 GFC007 (TRIM-family cluster) was counted before"),
    ("C_type_lectin", "c-type lectin domain",
     "manuscript gene-family copy numbers (Fig. gene family clusters panel A: 64 / 61); W35 GFC003 and U1b / W35 K6 estimates exist"),
    ("hatching_enzyme_2_like", "hatching enzyme 2-like",
     "manuscript gene-family copy numbers; W35 GFC089 (K2 / K6) and U1d hatching-enzyme SD group estimates exist (different copy sets: named in the comparison)"),
    ("aerolysin_like", "aerolysin-like",
     "manuscript gene-family copy numbers (3 / 10); U1b cohort depth is the population estimate of record; W35 GFC139; W36 F1 long-read depth"),
    ("histone_H2B_like", "histone h2b-like",
     "manuscript copy numbers (8 / 42; decision 29: '42 against 48 genes in total, 8 against 42 in the largest cluster'); no earlier cohort estimate"),
    ("TAAR", "trace amine-associated receptor",
     "manuscript gene-family copy numbers (154 / 152, Fig. panel A / D); no earlier cohort estimate"),
    ("CaSR_like", "extracellular calcium-sensing receptor-like",
     "family the engine was prepared for through lane L17 / W35 (GFC002, K2 / K6 estimates exist); not named with a copy number in the request list"),
]
NOT_INCLUDED = [
    ("U1d SD pair groups (hatching enzyme 1, heat shock, serine protease)", "SD groups, not gene-cluster families of the request; no v1.0.2 target table in the lane; U1d estimates exist (L17 rows A17-A21)"),
    ("5S rDNA", "not a gene-cluster family; competitor state / leakage / low-complexity rule are open author decisions (receipt A11); 5S words occur in satellite monomers"),
    ("tripartite motif-containing 16-like (39 / 29, same LG02 / LG08 locus)", "a second LiftOn label inside the TRIM-16 locus; decision 36 names the 45 / 41 trim16-like copies as the Fig. 3C family; kept out so that one family = one label"),
]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def ensure(*d):
    for x in d:
        os.makedirs(x, exist_ok=True)


# ------------------------------------------------------------------------------------------------ families
def lifton():
    t = pd.read_csv(LIFTON, sep="\t")
    t["start0"] = t.start - 1                # LiftOn GFF coordinates are 1-based inclusive
    return t


def cmd_families():
    ensure(RESULTS)
    t = lifton()
    rows = []
    for fid, lab, why in FAMILIES:
        s = t[t.fam == lab]
        g, m = s[s.hap == "Gar"], s[s.hap == "Mac"]
        rows.append(dict(family_id=fid, lifton_label=lab, included="yes", reason=why, n_copies_Gar=len(g), n_copies_Mac=len(m),
                         Gar_contigs=",".join(sorted(set(g.chrom))), Gar_span=f"{g.start0.min()}-{g.end.max()}" if len(g) else "",
                         Mac_contigs=",".join(sorted(set(m.chrom))), Mac_span=f"{m.start0.min()}-{m.end.max()}" if len(m) else "",
                         coordinates=LIFTON + " (LiftOn members; 1-based -> start0 = start - 1); same coordinates on v1.0.2 (only Gar LG15 1,806,486-4,039,272 and Mac LG15 26,034,390-26,947,880 masked)"))
    rows.append(dict(family_id="miR430", lifton_label="(W25 panel: junction / hairpin / spacer words of the Gar array C_gar_LG14 1,442,993-2,109,857)", included="yes",
                     reason="manuscript miR-430 copy numbers (924 annotated hairpins; 618 / 740 headline pending AD198); W25 30-fish table and the three-fish pilot = regression",
                     n_copies_Gar=924, n_copies_Mac=np.nan, Gar_contigs="C_gar_LG14", Gar_span="1442992-2109857", Mac_contigs="", Mac_span="",
                     coordinates=W.PANEL_TSV + " (W25 final panel; words re-screened on v1.0.2 in the panels step)"))
    for name, why in NOT_INCLUDED:
        rows.append(dict(family_id=name, included="no", reason=why))
    T = pd.DataFrame(rows)
    p = os.path.join(RESULTS, f"FAMILY_LIST_cohort_v102_{DATE}.tsv")
    T.to_csv(p, sep="\t", index=False, lineterminator="\n")
    print(T[["family_id", "included", "n_copies_Gar", "n_copies_Mac", "Gar_contigs", "Mac_contigs"]].to_string(index=False))
    print("written", p)


# ------------------------------------------------------------------------------------------------ panels
def upper_segments(seq, start0, min_len=K):
    """[(s, e)] reference coordinates of runs of upper-case A/C/G/T of at least min_len bp (soft-masked repeats and N out)."""
    a = np.frombuffer(seq, np.uint8)
    ok = np.isin(a, np.frombuffer(b"ACGT", np.uint8))
    out = []
    if not ok.any():
        return out
    d = np.diff(np.r_[0, ok.astype(np.int8), 0])
    st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    for s, e in zip(st, en):
        if e - s >= min_len:
            out.append((start0 + int(s), start0 + int(e)))
    return out


def write_targets(fid, lab, t, fai):
    s = t[t.fam == lab].sort_values(["hap", "chrom", "start0"])
    rows = []
    for r in s.itertuples():
        seq = core.fetch(REF102, fai, r.chrom, int(r.start0), int(r.end))
        copy = f"{fid}|{r.hap}|{r.gid}|{r.chrom}:{r.start0}"
        for i, (a, b) in enumerate(upper_segments(seq, int(r.start0))):
            rows.append(dict(target_id=f"{copy}|seg{i}", target_type="gene", target_class=fid, contig=r.chrom, start0=a, end=b,
                             strand="+", seq_id="", hypothetical=0, k_role="K2", estimator="", note="upper-case segment of the gene body",
                             haplotype="", **{"level:family": fid, "level:copy": copy}))
    T = pd.DataFrame(rows)
    p = os.path.join(PANELS, f"targets_{fid}.tsv")
    T.to_csv(p, sep="\t", index=False, lineterminator="\n")
    return p, T, s


def hap_counts(ks, hits, contigs):
    hit_idx, hit_contig, _pos = hits
    names = np.array([str(c) for c in contigs], dtype=object)
    is_gar = np.array([n.startswith("C_gar_") for n in names])
    g = np.bincount(hit_idx[is_gar[hit_contig]], minlength=ks.size) if hit_idx.size else np.zeros(ks.size, np.int64)
    m = np.bincount(hit_idx[~is_gar[hit_contig]], minlength=ks.size) if hit_idx.size else np.zeros(ks.size, np.int64)
    return g, m


def cmd_panels():
    ensure(PANELS, RESULTS)
    t0 = time.time()
    sha = core.sha256_file(REF102, memo_dir=CACHE)
    assert sha == SHA102, f"reference on disk {sha} is not the v1.0.2 file of SHA256SUMS.txt"
    fai = core.read_fai(REF102)
    t = lifton()
    S = nkmer.Settings(threads=2)
    tpaths, cand, info = {}, [], {}
    for fid, lab, _why in FAMILIES:
        p, T, s = write_targets(fid, lab, t, fai)
        tpaths[fid] = p
        bp = int((T.end - T.start0).sum())
        info[fid] = dict(n_gar=int((s.hap == "Gar").sum()), n_mac=int((s.hap == "Mac").sum()), n_segments=len(T),
                         gene_bp=int((s.end - s.start0).sum()), upper_bp=bp)
        for r in T.itertuples():
            cand.append(np.unique(core.kmers_of(core.fetch(REF102, fai, r.contig, r.start0, r.end), K)[0]))
        log(fid, info[fid])
    P = W.load_panel()
    w25 = core.kmers_from_strings(P.kmer.tolist(), K)
    neg = np.load(NEG_NPY).astype(np.uint64)
    union_ref = np.unique(np.concatenate(cand + [w25, neg]))
    log(f"reference pass on v1.0.2 for {union_ref.size:,} words (families {np.unique(np.concatenate(cand)).size:,}, W25 {w25.size:,}, NEG {neg.size:,})")
    ks, cnt, hits, contigs, rep = reference_counts(union_ref, K, REF102, CACHE, "F-C07c_cohort_union_v1.0.2", threads=2)
    log(rep.line(), f"({time.time() - t0:.0f} s)")
    gar_c, mac_c = hap_counts(ks, hits, contigs)
    del hits

    def look(words):
        i = np.searchsorted(ks, words)
        return gar_c[i], mac_c[i]
    rows = []
    # family panels: discover() per family on v1.0.2 (answered from the union pass in the cache)
    for fid, lab, _why in FAMILIES:
        t1 = time.time()
        tset = nkmer.TargetSet.from_tsv(tpaths[fid], reference=REF102)
        cat = nkmer.discover(tset, k=K, reference=REF102, cache_dir=CACHE, settings=S, haplotypes=HAP, background="own",
                             approved_reference_sha256=SHA102, near_match=False)
        cat.write(os.path.join(PANELS, fid), occurrences=False)
        m = cat.markers
        acc = (m.status == "ACCEPT").to_numpy()
        rg, rm = m["ref_in_target@Gar"].to_numpy(), m["ref_in_target@Mac"].to_numpy()
        og = m["off_target@Gar"].to_numpy()
        anc = pd.factorize(m.anchor_target)[0].astype(np.int64)
        pos = anc * 10_000_000 + m.anchor_pos0.to_numpy(np.int64)
        for cls, sel, mult, nunits, unit in ((f"{fid}|Gar_words", acc & (rg > 0) & (og == 0), rg, info[fid]["n_gar"], "Gar assembled copy"),
                                             (f"{fid}|Mac_only_words", acc & (rg == 0) & (rm > 0), rm, info[fid]["n_mac"], "Mac assembled copy")):
            d = pd.DataFrame(dict(kmer_int=m.kmer_int.to_numpy()[sel].astype(np.uint64), word_class=cls, family=fid, multiplicity=mult[sel],
                                  gc_count=m.gc_count.to_numpy()[sel], pos0=pos[sel], n_units=nunits, unit=unit, role="family_panel",
                                  panel_version=cat.panel_version))
            rows.append(d)
            info[fid][f"n_words_{cls.split('|')[1]}"] = int(sel.sum())
        info[fid].update(panel_version=cat.panel_version, n_candidates=int(len(m)), status_counts=m.status.value_counts().to_dict(),
                         seconds=round(time.time() - t1, 1))
        log(fid, {k_: v for k_, v in info[fid].items() if k_ != "status_counts"})
        del cat, m
    # miR-430: the W25 panel words, re-screened on v1.0.2 (a word whose Gar count changed is reported and left out)
    pn = (P.set == "panel").to_numpy()
    g, mm = look(w25)
    keep = pn & (g == P.array_count.fillna(-1).to_numpy())
    changed = pn & ~keep
    P.loc[changed, ["kmer", "class", "array_count"]].assign(gar_count_v102=g[changed], mac_count_v102=mm[changed]).to_csv(
        os.path.join(PANELS, "miR430_W25_words_changed_on_v1.0.2.tsv"), sep="\t", index=False, lineterminator="\n")
    units = {"hairpin": (924, "hairpin"), "junction": (924, "hairpin"), "spacer": (348, "unit")}
    for cl, (nu, un) in units.items():
        sel = keep & (P["class"] == cl).to_numpy()
        rows.append(pd.DataFrame(dict(kmer_int=w25[sel], word_class=f"miR430|{cl}_words", family="miR430", multiplicity=P.array_count.to_numpy()[sel],
                                      gc_count=P.gcb.to_numpy()[sel], pos0=np.arange(int(sel.sum())), n_units=nu, unit=un, role="family_panel",
                                      panel_version="W25_final_panel_2026-11-27 re-screened on v1.0.2")))
    info["miR430"] = dict(n_panel_words=int(pn.sum()), n_kept_v102=int(keep.sum()), n_changed_v102=int(changed.sum()))
    # control set 1: W25 genome-unique words, re-screened on v1.0.2 (Gar count exactly 1); control set 2: those inside BUSCO genes
    ct = ~pn
    c1 = ct & (g == 1)
    z = np.load(BUSCO_SUBSET, allow_pickle=True)
    inside_ct, gene_ct = z["inside"], z["gene"]
    inside = np.zeros(len(P), bool)
    gene = np.full(len(P), "", object)
    inside[np.flatnonzero(ct)] = inside_ct
    gene[np.flatnonzero(ct)] = gene_ct
    c2 = c1 & inside
    for name, sel in (("W25_genome_unique_words_v1.0.2", c1), ("W25_controls_inside_BUSCO_miniprot_genes_v1.0.2", c2)):
        rows.append(pd.DataFrame(dict(kmer_int=w25[sel], word_class=name, family="", multiplicity=1, gc_count=P.gcb.to_numpy()[sel],
                                      pos0=0, n_units=1, unit="", role="control", panel_version=name, group=gene[sel])))
    info["controls"] = dict(W25_controls=int(ct.sum()), gar_count_1_on_v102=int(c1.sum()), gar_count_not_1=int((ct & ~c1).sum()),
                            inside_busco_genes=int(c2.sum()), busco_genes=int(len(set(gene[c2]))))
    # NEG- absent words: absent from v1.0.2 on both haplotypes
    gn, mn = look(neg)
    nk = neg[(gn == 0) & (mn == 0)]
    rows.append(pd.DataFrame(dict(kmer_int=nk, word_class="NEG-absent_words", family="", multiplicity=1, gc_count=core.gc_count(nk, K),
                                  pos0=0, n_units=1, unit="", role="NEG", panel_version="NEG_random_31mers_absent_v1.0_Gar re-screened on v1.0.2")))
    info["NEG"] = dict(n=int(neg.size), absent_on_v102=int(nk.size))
    # W25 words in the L16 order (regression with the pilot arrays and the historical table)
    rows.append(pd.DataFrame(dict(kmer_int=w25, word_class="W25_all_words_in_panel_order", family="", multiplicity=0, gc_count=P.gcb.to_numpy(),
                                  pos0=np.arange(w25.size), n_units=0, unit="", role="regression", panel_version="W25_final_panel_2026-11-27")))
    Wt = pd.concat(rows, ignore_index=True)
    Wt["group"] = Wt.get("group", pd.Series("", index=Wt.index)).fillna("")
    union = np.unique(Wt.kmer_int.to_numpy(np.uint64))
    Wt["union_index"] = np.searchsorted(union, Wt.kmer_int.to_numpy(np.uint64))
    np.save(os.path.join(PANELS, "UNION_words.npy"), union)
    Wt.to_pickle(os.path.join(PANELS, "WORD_ROLES.pkl"))
    Wt.drop(columns=["kmer_int"]).groupby(["role", "word_class"]).size().reset_index(name="n_words").to_csv(
        os.path.join(PANELS, "WORD_ROLES_summary.tsv"), sep="\t", index=False, lineterminator="\n")
    man = dict(reference=REF102, sha256=sha, assembly=ASSEMBLY, union_words=int(union.size), union_hash=core.kmer_set_hash(union, K),
               families=info, built=datetime.datetime.now().isoformat(timespec="seconds"), seconds=round(time.time() - t0, 1),
               candidate_filter="upper-case (not soft-masked) A/C/G/T runs >= 31 bp of each LiftOn gene body (PROPOSAL, recorded)",
               panel_rule="discover() background own; Gar words = status ACCEPT, ref_in_target@Gar > 0, off_target@Gar = 0; multiplicity = ref_in_target@Gar; Mac-only words = ACCEPT, Gar 0, Mac > 0")
    json.dump(man, open(os.path.join(PANELS, "PANELS_manifest.json"), "w"), indent=1, default=str)
    print(json.dumps(info, indent=1, default=str))
    log(f"union {union.size:,} words; panels done in {time.time() - t0:.0f} s")


# ------------------------------------------------------------------------------------------------ fish
def fish_list():
    crams = sorted(f for f in os.listdir(CRAM_DIR) if f.endswith(".clip_out.full.cram"))
    rows = []
    reg = pd.read_csv(FILE_REGISTRY, sep="\t", encoding="utf-8-sig", dtype=str).fillna("") if os.path.exists(FILE_REGISTRY) else pd.DataFrame()
    for f in crams:
        fish = f.split("_")[0]
        idx = os.path.exists(os.path.join(CRAM_DIR, f + ".crai"))
        inreg = bool(len(reg)) and bool((reg.get("name", pd.Series(dtype=str)) == f).any())
        plat = reg[reg.name == f].data_type.iloc[0] if inreg and "data_type" in reg else ""
        rows.append(dict(fish=fish, cram=os.path.join(CRAM_DIR, f), bytes=os.path.getsize(os.path.join(CRAM_DIR, f)), crai=idx,
                         in_file_registry=inreg, platform_registry=plat, use=idx))
    return pd.DataFrame(rows)


def cmd_fishlist():
    T = fish_list()
    ensure(OUTD)
    T.to_csv(os.path.join(OUTD, "FISH_LIST.tsv"), sep="\t", index=False, lineterminator="\n")
    print(T.to_string(index=False))
    print(f"{int(T.use.sum())} indexed CRAMs used; skipped (no index, not indexed by this lane): {', '.join(T.fish[~T.use])}")


def available_mb():
    out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-Counter '\\Memory\\Available MBytes').CounterSamples.CookedValue"],
                         capture_output=True, text=True, timeout=120)
    return float(out.stdout.strip().splitlines()[-1].replace(",", "."))


def wsl_available_mb():
    """'available' of `free -m` inside the WSL VM, where the decode and the other WSL job (SatChain) run; None if WSL fails."""
    try:
        r = subprocess.run(WSL + ["free -m | awk '/^Mem:/{print $7}'"], capture_output=True, text=True, timeout=180)
        return float(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 and r.stdout.strip() else None
    except Exception:  # noqa: BLE001
        return None


def wait_memory(max_checks=12):
    """Bounded wait: one check every <= 10 minutes, at most max_checks. The rule (>= 3 GB free) is applied to the WSL VM's
    available memory (the decode runs there, beside the SatChain job); the Windows value is logged beside it and must be
    >= 500 MB. Returns (ok, text)."""
    for i in range(max_checks):
        w, v = available_mb(), wsl_available_mb()
        txt = f"WSL available {v} MB, Windows available {w:.0f} MB"
        if v is None:
            return False, txt + " (WSL did not answer)"
        if v >= MIN_FREE_MB and w >= 500:
            return True, txt
        log(f"{txt}: under the rule; waiting 10 min (check {i + 1} of {max_checks})")
        time.sleep(600)
    return False, txt


def wsl_ok():
    try:
        r = subprocess.run(WSL + ["echo wsl_ok && samtools --version | head -1 && python3 -c 'import numpy; print(numpy.__version__)'"],
                           capture_output=True, text=True, timeout=180)
        return r.returncode == 0 and "wsl_ok" in r.stdout, (r.stdout + r.stderr).strip()[-400:]
    except Exception as e:  # noqa: BLE001
        return False, repr(e)


def feed(path, stdin, limit_bytes=0):
    with open(path, "rb") as f:
        n = 0
        try:
            while True:
                b = f.read(4 << 20)
                if not b:
                    break
                stdin.write(b)
                n += len(b)
                if limit_bytes and n >= limit_bytes:
                    break
        except (BrokenPipeError, OSError):
            pass
        finally:
            try:
                stdin.close()
            except OSError:
                pass


def check_header(cram, out):
    p = subprocess.Popen(WSL + ["samtools view -H -"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    th = threading.Thread(target=feed, args=(cram, p.stdin, 64 << 20), daemon=True)
    th.start()
    hdr = p.stdout.read().decode()
    p.wait()
    with open(os.path.join(out, "cram_header_SQ_PG.txt"), "w", newline="\n") as fh:
        fh.write("\n".join(l for l in hdr.splitlines() if l.startswith(("@SQ", "@PG", "@HD"))) + "\n")
    sq = [dict(x.split(":", 1) for x in l.split("\t")[1:]) for l in hdr.splitlines() if l.startswith("@SQ")]
    fai = core.read_fai(REF_GAR_V10)
    same = [s["SN"] for s in sq] == list(fai) and all(int(s["LN"]) == fai[s["SN"]][0] for s in sq)
    return dict(n_sq=len(sq), sq_match_reference_fai=bool(same), no_ref_in_PG="no_ref" in hdr)


def fish_done(fish, mapq_edges=None, read_source=None, words_hash=None):
    """Per-fish checkpoint: RUN_META.json complete + DRIVER_OK.json with exit 0. With mapq_edges / read_source /
    words_hash the store must also be of that mode and word list (a store of another mode or another word list is not
    this pass's checkpoint: the caller stops)."""
    d = os.path.join(FISHD, fish)
    try:
        m = json.load(open(os.path.join(d, "RUN_META.json")))
    except (OSError, ValueError):
        return False
    if words_hash is not None and m.get("words_hash") != words_hash:
        sys.exit(f"REFUSED: {d} holds a store counted on another word list (words_hash {str(m.get('words_hash'))[:12]}..., this "
                 f"panels root {words_hash[:12]}...): give another --out-root")
    try:
        ok = json.load(open(os.path.join(d, "DRIVER_OK.json")))
    except (OSError, ValueError):
        return False
    if mapq_edges is not None and tuple(m.get("mapq_edges", edges_tuple(DEFAULT_EDGES))) != edges_tuple(mapq_edges):
        sys.exit(f"REFUSED: {d} holds a store with MAPQ edges {m.get('mapq_edges', [20])}, asked {mapq_edges}: give another --out-root")
    if read_source is not None and m.get("read_source", "full") != read_source:
        sys.exit(f"REFUSED: {d} holds a store with read source {m.get('read_source')}, asked {read_source}: give another --out-root")
    return bool(m.get("complete")) and ok.get("wsl_exit") == 0


def bed_fingerprint(bed):
    import hashlib
    return hashlib.sha256(open(bed, "rb").read()).hexdigest()[:16]


def wsl_d(p):
    p = os.path.abspath(p)
    return "/mnt/" + p[0].lower() + p[2:].replace("\\", "/")


def pipeline_text(fish, cram, union, wout, src, max_records=0, mapq_edges=DEFAULT_EDGES, read_source="full", bed=None):
    """The bash pipeline of one fish (text only; nothing is run here). Default arguments give the text of the cohort
    run of 1 Dec, character for character."""
    new_mode = edges_tuple(mapq_edges) != edges_tuple(DEFAULT_EDGES) or read_source != "full"
    err = wout + "/samtools_view.err"
    head = f" | head -n {max_records}" if max_records else ""
    extra = (f" --mapq-edges {','.join(map(str, edges_tuple(mapq_edges)))}" if new_mode else "") + \
            (f" --read-source {read_source}" if read_source != "full" else "")
    if read_source == "full":
        view = f"samtools view -@6 -F 0x900 -T '{REF_WSL}' - 2> '{err}'"
    else:
        # region-first: records placed in the BED (each once: -M), then the unplaced records ('*'); samtools opens the
        # CRAM and its index itself (no stdin feed). '&&': a failure of the first call fails the pipeline (pipefail).
        src = src.replace("|all records", f"|regions+unmapped|bed:{os.path.basename(bed)}:{bed_fingerprint(bed)}")
        v = f"samtools view -@6 -F 0x900 -T '{REF_WSL}'"
        view = f"{{ {v} -M -L '{wsl_d(bed)}' '{wsl_d(cram)}' && {v} '{wsl_d(cram)}' '*'; }} 2> '{err}'"
    return (f"export REF_PATH=/nonexistent REF_CACHE=/nonexistent PYTHONDONTWRITEBYTECODE=1; set -o pipefail; "
            f"{view}{head} | cut -f2,5,10,11 | "
            f"python3 -B -W ignore '{GLUE}' --stdin --fish {fish} --words '{wsl_d(union)}' --out '{wout}' "
            f"--qs {','.join(map(str, QS))} --source-id '{src}'" + extra + (f" --max-records {max_records}" if max_records else ""))


def cmd_count(fish, go=False, max_records=0, mapq_edges=DEFAULT_EDGES, read_source="full", bed=None):
    """One fish, one WSL pipeline. Default arguments = the cohort run of 1 Dec (full decode, four groups, cohort folder).
    mapq_edges other than '20' or a region read source: only under a new --out-root (set_out_root)."""
    if not go:
        sys.exit("count runs samtools under WSL: pass --go")
    new_mode = edges_tuple(mapq_edges) != edges_tuple(DEFAULT_EDGES) or read_source != "full" or extended_panels()
    if new_mode and os.path.normcase(os.path.abspath(FISHD)) == os.path.normcase(os.path.abspath(COHORT_FISHD)):
        sys.exit("REFUSED: --mapq-edges / --read-source / --panels-root other than the defaults need --out-root <NEW folder> "
                 "(the cohort run folder is never written by the MAPQ intervals pass or with another word list)")
    if read_source not in ("full", "regions+unmapped"):
        sys.exit("read source of this driver: full | regions+unmapped")
    if read_source != "full" and not (bed and os.path.exists(bed)):
        sys.exit("--read-source regions+unmapped needs --bed <merged, sorted BED in the CRAM's frame> (fc07e_mapq_bins.py bed)")
    if fish_done(fish, mapq_edges if new_mode else None, read_source if new_mode else None,
                 union_hash() if new_mode else None) and not max_records:
        log(fish, "already counted (checkpoint)")
        return 0
    union = os.path.join(PANELS, "UNION_words.npy")
    assert os.path.exists(union), "run the panels step first"
    T = fish_list().set_index("fish")
    if fish not in T.index or not T.loc[fish, "use"]:
        sys.exit(f"{fish}: not an indexed CRAM on disk (skipped by rule)")
    ok, av = wait_memory()
    if not ok:
        log(f"STOP: memory stayed under the rule ({av})")
        return 2
    ok, txt = wsl_ok()
    if not ok:
        log("STOP: WSL health check failed (not retried):", txt)
        return 3
    cram = T.loc[fish, "cram"]
    tag = fish + (f"_head{max_records}" if max_records else "")
    out = os.path.join(FISHD, tag)
    ensure(out)
    hdr = check_header(cram, out)
    if not hdr["sq_match_reference_fai"]:
        log("STOP: CRAM @SQ do not match the Gar v1.0 .fai")
        return 4
    wout = wsl_d(out)             # '/mnt/d/...' for the cohort folder, as before; correct for a root on another drive too
    src = f"cram|{fish}|{nkmer.readers.file_fingerprint(cram)}|samtools view -F 0x900 (WSL)|records=primary|all records"
    cmd = pipeline_text(fish, cram, union, wout, src, max_records, mapq_edges, read_source, bed)
    json.dump(dict(header=hdr, wsl_pipeline=cmd, cram=cram, launched=time.strftime("%Y-%m-%d %H:%M:%S"), memory_check=av,
                   mapq_edges=list(edges_tuple(mapq_edges)), read_source=read_source, bed=bed),
              open(os.path.join(out, "LAUNCH.json"), "w"), indent=1)
    t0 = time.time()
    with open(os.path.join(out, "LOG.txt"), "ab") as logf:
        if read_source == "full":
            p = subprocess.Popen(WSL + [cmd], stdin=subprocess.PIPE, stdout=logf, stderr=subprocess.STDOUT)
            th = threading.Thread(target=feed, args=(cram, p.stdin), daemon=True)
            th.start()
        else:
            p = subprocess.Popen(WSL + [cmd], stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT)
        rc = p.wait()
    secs = time.time() - t0
    errtxt = open(os.path.join(out, "samtools_view.err")).read() if os.path.exists(os.path.join(out, "samtools_view.err")) else "(no file)"
    # with `head` the pipeline ends early on purpose (SIGPIPE): only a full run is a checkpoint
    json.dump(dict(wsl_exit=rc, seconds=round(secs, 1), samtools_err=errtxt[-2000:], finished=time.strftime("%Y-%m-%d %H:%M:%S")),
              open(os.path.join(out, "DRIVER_OK.json" if (rc == 0 and not max_records) else "DRIVER_FAILED.json"), "w"), indent=1)
    log(fish, f"wsl exit {rc}, {secs:.0f} s, samtools stderr: {errtxt.strip()[:200] or '(empty)'}")
    return 0 if rc == 0 else 5


# ------------------------------------------------------------------------------------------------ estimates
def policies():
    out = []
    for q in QS:
        for dup in ("included", "excluded"):
            for mq in ("all", "ge20"):
                groups = [g for g in ("N_lo", "N_hi", "D_lo", "D_hi") if (dup == "included" or g[0] == "N") and (mq == "all" or g.endswith("hi"))]
                out.append((q, dup, mq, groups, f"minQ={q}|duplicates {dup}|MAPQ {'all (0 included)' if mq == 'all' else '>= 20 only'}"))
    return out


def store_groups(d, groups):
    """Names of the count arrays in folder d that add up to the default groups asked (N_lo, N_hi, D_lo, D_hi).
    A store of the cohort run: the names themselves. A MAPQ interval store: through RUN_META.json legacy_map (exact
    sums; fc07c_stream_count.legacy_map), refused when the store cannot rebuild them (20 not among its edges)."""
    try:
        meta = json.load(open(os.path.join(d, "RUN_META.json")))
    except (OSError, ValueError):
        return list(groups)
    if "mapq_edges" not in meta:
        return list(groups)
    lm = meta.get("legacy_map")
    if not lm:
        raise ValueError(f"{d}: MAPQ edges {meta['mapq_edges']} do not hold 20: the default lo / hi groups cannot be rebuilt")
    return [x for g in groups for x in lm[g]]


def load_counts(fish, q, groups, tag=None):
    d = os.path.join(FISHD, tag or fish)
    return sum(np.load(os.path.join(d, f"counts_{g}_q{q}.npy")).astype(np.int64) for g in store_groups(d, groups))


def cmd_estimate(fish, tag=None):
    d = os.path.join(FISHD, tag or fish)
    meta = json.load(open(os.path.join(d, "RUN_META.json")))
    if meta.get("read_source", "full") != "full":
        sys.exit(f"estimate is for full-decode stores; {d} is '{meta.get('read_source')}' (the genome-wide control words lie "
                 "outside a region list): use fc07e_mapq_bins.py parity / bins")
    union = np.load(os.path.join(PANELS, "UNION_words.npy"))
    assert meta["n_words"] == union.size and meta["words_hash"] == core.kmer_set_hash(union, K), "counts are not for this union"
    Wt = pd.read_pickle(os.path.join(PANELS, "WORD_ROLES.pkl"))
    fam = Wt[Wt.role == "family_panel"].reset_index(drop=True)
    ctl = {n: g.reset_index(drop=True) for n, g in Wt[Wt.role == "control"].groupby("word_class")}
    negw = Wt[Wt.role == "NEG"]
    units = {c: (float(g.n_units.iloc[0]), g.unit.iloc[0]) for c, g in fam.groupby("word_class")}
    words = fam[["kmer_int", "word_class", "multiplicity", "gc_count", "pos0"]].copy()
    plat = platform_of(fish)
    est_all, neg_all, gate_all, sup_all, side_all = [], [], [], [], []
    for q, dup, mq, groups, pol in policies():
        c = load_counts(fish, q, groups, tag)
        sets = {}
        for name, g in ctl.items():
            cv = c[g.union_index.to_numpy()].astype(float)
            sets[name] = (g.gc_count.to_numpy(), cv, g.group.to_numpy()) if "BUSCO" in name else (g.gc_count.to_numpy(), cv)
        original = q == 0 and dup == "included" and mq == "all"
        r = gate.fish_report(fish, words, c[fam.union_index.to_numpy()].astype(float), sets, K, units, read_source="full", policy=pol,
                             absent_counts=c[negw.union_index.to_numpy()].astype(float), n_boot=100 if original else 20,
                             panel_version="F-C07c cohort panels v1.0.2 (see PANELS_manifest.json)", platform=plat,
                             panel_reference_sha256=SHA102, approved_reference_sha256=SHA102, assembly_version=ASSEMBLY)
        led = r["ledger"]
        ev = os.path.join(d, "estimates.tsv")
        led.run("C09", ev + " (policy column: duplicates included / excluded)", "duplicates in / out from the same stream, target and control words alike")
        led.run("C10", ev + " (policy column: minQ 0 / 20)", "base-quality masking 0 / 20, same routine for target and control words")
        led.not_tested("C11", "no K6 depth in this pass (the stream carries FLAG / MAPQ / SEQ / QUAL only); the k-mer counts are given side by side for all records and for records with MAPQ >= 20 (policy column)")
        led.not_tested("C12", "no depth estimate in this pass; earlier depth estimates (U1b / W35 K6) are compared in the report, not in one table")
        led.not_tested("C13", "full decode is the read source of these rows; region-vs-full parity concerns region-mode rows (three-fish parity reported separately)")
        led.not_tested("C14", "fixture only: synthetic spikes TESTED in code\\tests (test_fc07b_depth, test_nkmer); no spiked reads in this fish's stream")
        for cid in ("C15", "C16", "C17"):
            led.not_tested(cid, "leave-copy / group / lineage-out of the v1.0.2 family catalogues not run in this pass (reference-side step, prepared by validation.leave_copy_out)")
        led.not_tested("C18", "control set W25_genome_unique_words_v1.0.2 carries no exclusion mask (only the v1.0.2 re-screen, Gar count 1); the BUSCO subset records the v1.0.2 mask")
        led.not_tested("C19", "no long reads exist for the cohort fish")
        gt, fails = gate.gate_table(led)
        gt["policy"] = pol
        e = r["estimates"]
        e["policy"], e["min_base_quality"], e["duplicates"], e["mapq"] = pol, q, dup, mq
        e["family"] = e.target.str.split("|").str[0]
        e["call_gate"] = gt.call_gate.iloc[0]
        e["gate_failures"] = "; ".join(fails)
        for row in gt.itertuples():
            e[f"gate_{row.control_id}"] = row.gate_state
        ab = r["neg"][r["neg"].target == "NEG-absent_words"]
        e["NEG_absent_share_seen"] = float(ab.share_words_seen.iloc[0]) if len(ab) else np.nan
        e["NEG_absent_n_words"] = int(ab.n_words.iloc[0]) if len(ab) else 0
        e["record_status"] = np.where(e.call_gate == "PASS", "ESTIMATE_GATE_PASSED", "NOT_OF_RECORD_GATE_FAILED")
        est_all.append(e)
        neg = r["neg"]
        neg["policy"] = pol
        neg_all.append(neg)
        gate_all.append(gt)
        s = r["support"]
        s.insert(0, "sample", fish)
        s["policy"] = pol
        sup_all.append(s)
        sd = r["side_by_side"]
        sd["policy"] = pol
        side_all.append(sd)
    kw = dict(sep="\t", index=False, lineterminator="\n")
    E = pd.concat(est_all, ignore_index=True)
    E.to_csv(os.path.join(d, "estimates.tsv"), **kw)
    pd.concat(neg_all, ignore_index=True).to_csv(os.path.join(d, "neg_rows.tsv"), **kw)
    pd.concat(gate_all, ignore_index=True).to_csv(os.path.join(d, "gate.tsv"), **kw)
    pd.concat(sup_all, ignore_index=True).to_csv(os.path.join(d, "gc_support.tsv"), **kw)
    pd.concat(side_all, ignore_index=True).to_csv(os.path.join(d, "control_sets_side_by_side.tsv"), **kw)
    reg = regression(fish, tag)
    json.dump(reg, open(os.path.join(d, "REGRESSION.json"), "w"), indent=1, default=str)
    o = E[(E.policy == policies()[0][4]) & (E.estimator == "ratio_of_sums")]
    log(fish, "estimates (minQ 0, dup incl, MAPQ all, ratio of sums):\n" +
        o.pivot_table(index="target", columns="control_set", values="estimate").round(1).to_string())
    log(fish, "regression:", json.dumps(reg, default=str)[:600])
    return E


def regression(fish, tag=None):
    """W25 words: equal to the pilot's L16 arrays (pilot fish) and the W25 formula against the historical 30-fish table."""
    Wt = pd.read_pickle(os.path.join(PANELS, "WORD_ROLES.pkl"))
    rg = Wt[Wt.role == "regression"].sort_values("pos0")
    idx = rg.union_index.to_numpy()
    P = W.load_panel()
    out = dict(fish=fish)
    for q in QS:
        n = load_counts(fish, q, ["N_lo", "N_hi"], tag)[idx]
        dd = load_counts(fish, q, ["D_lo", "D_hi"], tag)[idx]
        pd_ = os.path.join(PILOT_RUNS, fish)
        if os.path.exists(os.path.join(pd_, f"counts_nondup_q{q}.npy")):
            a = np.load(os.path.join(pd_, f"counts_nondup_q{q}.npy"))
            b = np.load(os.path.join(pd_, f"counts_duponly_q{q}.npy"))
            out[f"pilot_nondup_q{q}_words_equal"] = int((a == n).sum())
            out[f"pilot_duponly_q{q}_words_equal"] = int((b == dd).sum())
            out[f"pilot_n_words"] = int(a.size)
            out[f"pilot_q{q}_PASS"] = bool((a == n).all() and (b == dd).all())
        if q == 0:
            try:
                r = W.w25_row(P, (n + dd).astype(float), fish)
            except ValueError as e:          # e.g. a test stream too short for any control depth
                out["historical_W25_PASS"] = f"not computable: {e}"
                continue
            H = pd.read_csv(HIST_KMER, sep="\t", comment="#").set_index("sample")
            if fish in H.index:
                diffs = {c: (r[c], H.loc[fish, c]) for c in H.columns if c in r and not np.isclose(float(r[c]), float(H.loc[fish, c]), rtol=0, atol=1e-9)}
                out["historical_W25_columns_compared"] = len([c for c in H.columns if c in r])
                out["historical_W25_columns_different"] = diffs
                out["historical_W25_PASS"] = not diffs
            else:
                out["historical_W25_PASS"] = "fish not in the historical table"
            out["w25_hairpins_junction"] = r.get("hairpins_junction")
    try:
        m = json.load(open(os.path.join(PILOT_RUNS, fish, "RUN_META.json")))
        mine = json.load(open(os.path.join(FISHD, tag or fish, "RUN_META.json")))
        out["pilot_records"], out["records"] = m["records"], mine["records"]
        out["records_equal_pilot"] = m["records"] == mine["records"]
    except (OSError, KeyError, ValueError):
        pass
    return out


def platform_of(fish):
    try:
        f = pd.read_csv(FILE_REGISTRY, sep="\t", encoding="utf-8-sig", dtype=str).fillna("")
        hit = f[f.name.str.startswith(fish + "_") & f.name.str.endswith(".cram")]
        return (hit.data_type.iloc[0] + " (file registry)") if len(hit) else "Illumina (author 1 Dec; not in the file registry)"
    except Exception as e:  # noqa: BLE001
        return f"file registry not readable: {e}"


# ------------------------------------------------------------------------------------------------ run + resume
RESUME_BEGIN = "<!-- F-C07c cohort run: begin (rewritten by fc07c_cohort_gfc.py after every fish) -->"
RESUME_END = "<!-- F-C07c cohort run: end -->"


def write_resume(note=""):
    T = fish_list()
    done = [f for f in T.fish[T.use] if fish_done(f) and os.path.exists(os.path.join(FISHD, f, "estimates.tsv"))]
    counted = [f for f in T.fish[T.use] if fish_done(f)]
    todo = [f for f in order_fish() if f not in done]
    secs = []
    for f in counted:
        try:
            secs.append(json.load(open(os.path.join(FISHD, f, "DRIVER_OK.json")))["seconds"])
        except (OSError, KeyError, ValueError):
            pass
    proj = (np.mean(secs) * len(todo) / 3600) if secs else np.nan
    block = "\n".join([
        RESUME_BEGIN,
        f"## Part 2 cohort run (state at {time.strftime('%Y-%m-%d %H:%M')}, machine clock)",
        f"Outputs (large): `{OUTD}`; per fish `fish\\<FISH>\\` (counts_*.npy, RUN_META.json, DRIVER_OK.json, estimates.tsv, gate.tsv, REGRESSION.json).",
        f"Fish counted + estimated: {len(done)} of {int(T.use.sum())}: {', '.join(done) or '-'}",
        f"Counted, estimate missing: {', '.join(sorted(set(counted) - set(done))) or '-'}",
        f"Still to do (in this order): {', '.join(todo) or '-'}",
        f"Seconds per fish (count step): {', '.join(str(int(s)) for s in secs) or '-'}; projection for the rest: {proj:.1f} h" if secs else "Projection: no fish counted yet",
        "Resume (one fish at a time, memory and WSL checks inside):",
        "  `cd F:\\data\\_WL_GFC_SD_closure_2026-11-29\\L09_nucleotide_kmer_engine\\code; python -B pilot\\fc07c_cohort_gfc.py run --go`",
        "  then `python -B pilot\\fc07c_cohort_gfc.py report`. A fish folder without DRIVER_OK.json is counted again (no partial reuse).",
        f"Note: {note}" if note else "",
        RESUME_END])
    p = os.path.join(LANE, "RESUME_STATE.md")
    txt = open(p, encoding="utf-8").read()
    if RESUME_BEGIN in txt:
        txt = txt[:txt.index(RESUME_BEGIN)] + block + txt[txt.index(RESUME_END) + len(RESUME_END):]
    else:
        txt = txt.rstrip() + "\n\n" + block + "\n"
    tmp = p + ".tmp"
    open(tmp, "w", encoding="utf-8", newline="\n").write(txt)
    os.replace(tmp, p)


def order_fish():
    T = fish_list()
    use = list(T.fish[T.use])
    return [f for f in PILOT_FISH if f in use] + sorted(f for f in use if f not in PILOT_FISH)


def cmd_run(go, max_fish=0):
    if not go:
        sys.exit("run starts WSL decodes: pass --go")
    n = 0
    est_proc = None              # the estimate of fish i runs (Windows) while fish i+1 is decoded (WSL)

    def wait_est():
        nonlocal est_proc
        if est_proc is not None:
            rc_ = est_proc.wait()
            log("estimate subprocess exit", rc_)
            est_proc = None
            write_resume()
    for fish in order_fish():
        if max_fish and n >= max_fish:
            break
        if fish_done(fish) and os.path.exists(os.path.join(FISHD, fish, "estimates.tsv")):
            continue
        if not fish_done(fish):
            rc = cmd_count(fish, go=True)
            if rc:
                wait_est()
                write_resume(f"stopped before / during {fish} (code {rc}: 2 memory, 3 WSL health, 4 header, 5 pipeline exit); nothing retried")
                sys.exit(rc)
        reg = regression(fish)
        json.dump(reg, open(os.path.join(FISHD, fish, "REGRESSION.json"), "w"), indent=1, default=str)
        log(fish, "regression", json.dumps(reg, default=str)[:500])
        if fish in PILOT_FISH and not all(reg.get(f"pilot_q{q}_PASS", False) for q in QS):
            wait_est()
            write_resume(f"REGRESSION FAILED for pilot fish {fish}: the other fish are not trusted; stopped")
            sys.exit(6)
        wait_est()
        est_proc = subprocess.Popen([sys.executable, "-B", "-W", "ignore", os.path.abspath(__file__), "estimate", "--fish", fish],
                                    stdout=open(os.path.join(FISHD, fish, "LOG_estimate.txt"), "w"), stderr=subprocess.STDOUT)
        n += 1
        write_resume()
    wait_est()
    write_resume()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["families", "panels", "fishlist", "count", "estimate", "run", "report"])
    ap.add_argument("--fish", default="")
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--max-fish", type=int, default=0)
    ap.add_argument("--max-records", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--mapq-edges", default=DEFAULT_EDGES, help="count: MAPQ interval edges (default 20 = the cohort run's four groups)")
    ap.add_argument("--out-root", default="", help="NEW output root of the MAPQ intervals pass (per-fish folders in <root>\\fish)")
    ap.add_argument("--read-source", default="full", choices=["full", "regions+unmapped"])
    ap.add_argument("--bed", default="", help="count with --read-source regions+unmapped: the region list")
    ap.add_argument("--panels-root", default="", help="extended panels root (L09 list + additional panels); needs --out-root")
    a = ap.parse_args()
    if a.panels_root:
        if a.cmd not in ("count", "estimate"):
            sys.exit("--panels-root belongs to count / estimate (other steps of the extended pass: fc07e_mapq_bins.py)")
        if not a.out_root:
            sys.exit("REFUSED: --panels-root needs --out-root <NEW folder> (the cohort stores are indexed on the L09 word list)")
        set_panels_root(a.panels_root)
    if a.out_root:
        if a.cmd not in ("count", "estimate"):
            sys.exit("--out-root belongs to count / estimate (the interval pass has its own loop: fc07e_mapq_bins.py run)")
        set_out_root(a.out_root)
    if a.cmd == "families":
        cmd_families()
    elif a.cmd == "panels":
        cmd_panels()
    elif a.cmd == "fishlist":
        cmd_fishlist()
    elif a.cmd == "count":
        sys.exit(cmd_count(a.fish, a.go, a.max_records, a.mapq_edges, a.read_source, a.bed or None))
    elif a.cmd == "estimate":
        cmd_estimate(a.fish, a.tag or None)
    elif a.cmd == "run":
        cmd_run(a.go, a.max_fish)
    elif a.cmd == "report":
        from fc07c_cohort_report import cmd_report
        cmd_report()


if __name__ == "__main__":
    main()
