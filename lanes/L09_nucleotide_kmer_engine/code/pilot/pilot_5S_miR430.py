"""Bounded real pilot of the nucleotide k-mer engine: 5S rDNA and miR-430 only, against the prior pilots.
NOT cohort production. Addendum 1 to F-C07, 2026-11-29.

  python pilot_5S_miR430.py targets     build the target tables from the existing lane tables (reads no genome sequence
                                        except 200-bp control windows through the .fai)
  python pilot_5S_miR430.py reference   reference-side discovery and specificity on the approved combined reference
                                        (one scan pass for all sets, then cached); writes the comparison tables
  python pilot_5S_miR430.py reads       PREPARED, NOT RUN: prints the read-count plan; refuses to count without
                                        --go (the coordinator's go) and a BAM / FASTQ route for the CRAMs

Inputs are named in pilot_inputs.json (data, next to this file). Outputs go to the D: folder named there.
Target sets (each is its own TargetSet; nested features are separate sets, the array is a context interval):
  MIR430_S0_array      the whole array as one target per haplotype  = regression against the W25 k-mer pilot panel
  MIR430_S1_hairpins   one target per annotated 70-nt precursor     (class MIR430_HAIRPIN)
  MIR430_S2_junctions  hairpin-spacer junctions, >= 8 nt each side  (class MIR430_UNIT_JUNCTION; the pilot's 'junction')
  MIR430_S3_units      full repeat units of the W25 unit table      (class MIR430_UNIT)
  5S_S5_Gar / _Mac     every 5S copy of lane L01 (gene +- 100 bp), the other haplotype's copies as context
  CONTROLS_S9          single-copy candidate windows, 200 bp, both haplotypes
Class mapping for 5S (a proposal of this script, not approved): repeat_context satDNA_associated -> 5S_SAT;
else integrity truncated -> 5S_PARTIAL; else (intact, divergent) -> 5S_FULL.
"""
from __future__ import annotations

import csv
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
from nkmer.cache import reference_counts  # noqa: E402

CFG = json.load(open(os.path.join(HERE, "pilot_inputs.json")))
OUT = CFG["out_dir"]
TDIR = os.path.join(OUT, "targets")
K = 31
HEAD = ["target_id", "target_type", "target_class", "contig", "start0", "end", "strand", "seq_id", "hypothetical", "k_role",
        "estimator", "note", "haplotype", "level:family", "level:subfamily", "level:locus", "level:copy"]
SETS = ["MIR430_S0_array", "MIR430_S1_hairpins", "MIR430_S2_junctions", "MIR430_S3_units", "5S_S5_Gar", "5S_S5_Mac", "CONTROLS_S9"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def write_table(name, rows):
    os.makedirs(TDIR, exist_ok=True)
    p = os.path.join(TDIR, name + ".tsv")
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(HEAD)
        for r in rows:
            w.writerow([r.get(h, "") for h in HEAD])
    log(f"wrote {p} ({len(rows):,} rows)")


def row(tid, ttype, tclass, contig, s, e, strand="+", fam="", sub="", loc="", note="", role=""):
    return {"target_id": tid, "target_type": ttype, "target_class": tclass, "contig": contig, "start0": int(s), "end": int(e),
            "strand": strand, "hypothetical": 0, "k_role": role, "note": note, "level:family": fam, "level:subfamily": sub,
            "level:locus": loc, "level:copy": tid if fam else ""}


def cmd_targets():
    fai = core.read_fai(CFG["reference"])
    ann = {g: pd.read_csv(CFG[f"mir430_annot_{g}"], sep="\t") for g in ("Gar", "Mac")}
    arr = {"Gar": ("C_gar_LG14", CFG["mir430_array_Gar_start0"], CFG["mir430_array_Gar_end"])}
    m = ann["Mac"][ann["Mac"].chrom == "C_mac_LG27"]
    arr["Mac"] = ("C_mac_LG27", int(m.start.min()) - 1, int(m.end.max()))
    ctx = [row(f"MIR430_array_{g}", "context", "MIR430_ARRAY", c, s, e, note="array interval (context)") for g, (c, s, e) in arr.items()]
    write_table("MIR430_S0_array", [row(f"MIR430_array_{g}", "repeat_unit", "MIR430_ARRAY", c, s, e, fam=f"MIR430_{g}",
                                        note="whole array as one target: regression against the W25 k-mer panel")
                                    for g, (c, s, e) in arr.items()])
    hp, jn = [], []
    for g, a in ann.items():
        c0, s0, e0 = arr[g]
        for r in a.itertuples():
            tid = dict(x.split("=", 1) for x in r.attr.split(";"))["ID"]
            s, e = int(r.start) - 1, int(r.end)
            inside = r.chrom == c0 and s >= s0 and e <= e0
            fam = f"MIR430_{g}" if inside else f"MIR430_{g}_outside_array"
            hp.append(row(tid, "repeat_unit", "MIR430_HAIRPIN", r.chrom, s, e, r.strand, fam=fam, loc=f"{r.chrom}"))
            for tag, b in (("L", s), ("R", e)):
                jn.append(row(f"{tid}_j{tag}", "repeat_unit", "MIR430_UNIT_JUNCTION", r.chrom, max(0, b - (K - 8)), b + (K - 8),
                              r.strand, fam=fam + "_junction", loc=f"{r.chrom}", role="K5",
                              note="every 31-mer has >= 8 nt on each side of the precursor end (W25 pilot rule)"))
    write_table("MIR430_S1_hairpins", hp + ctx)
    write_table("MIR430_S2_junctions", jn + ctx)
    u = pd.read_csv(CFG["mir430_unit_table"], sep="\t")
    u = u[u.hap.isin(["Gar1_fClaHyb", "Mac1_fClaHyb"])]
    un = [row(r.unit_id, "repeat_unit", "MIR430_UNIT", r.record, int(r.start1) - 1, int(r.end1), r.strand,
              fam="MIR430_Gar" if r.hap.startswith("Gar") else "MIR430_Mac", loc=r.record,
              note=f"full_unit={r.full_unit};hairpins={r.hairpins}") for r in u.itertuples()]
    write_table("MIR430_S3_units", un + ctx)
    cop = {}
    for g in ("Gar", "Mac"):
        d = pd.read_csv(CFG[f"5S_copies_{g}"], sep="\t")
        rows = []
        for r in d.itertuples():
            cls = "5S_SAT" if r.repeat_context == "satDNA_associated" else ("5S_PARTIAL" if r.integrity == "truncated" else "5S_FULL")
            L = fai[r.chrom][0]
            rf = r.run_family if isinstance(r.run_family, str) and r.run_family else "no_run"
            rows.append(row(r.copy_id, "repeat_unit", cls, r.chrom, max(0, int(r.start0) - 100), min(L, int(r.end) + 100), r.strand,
                            fam=f"{g}:{r.category}", sub=f"{g}:{rf}", loc=f"{g}:{r.locus}",
                            note=f"spatial={r.spatial};integrity={r.integrity};context={r.repeat_context}"))
        cop[g] = rows
    for g, o in (("Gar", "Mac"), ("Mac", "Gar")):
        other = [dict(x, target_type="context", **{"level:family": "", "level:subfamily": "", "level:locus": "", "level:copy": ""})
                 for x in cop[o]]
        write_table(f"5S_S5_{g}", cop[g] + other)
    rng = np.random.default_rng(20261129)
    names = [c for c in fai if c.startswith(("C_gar_LG", "C_mac_LG"))]
    w = np.array([fai[c][0] for c in names], float)
    ctrl, tries = [], 0
    want = CFG["n_control_windows_per_haplotype"]
    got = {"Gar": 0, "Mac": 0}
    while min(got.values()) < want and tries < 200000:
        tries += 1
        c = names[rng.choice(len(names), p=w / w.sum())]
        g = "Gar" if c.startswith("C_gar") else "Mac"
        if got[g] >= want:
            continue
        s = int(rng.integers(0, fai[c][0] - 200))
        seq = core.fetch(CFG["reference"], fai, c, s, s + 200)
        if len(seq) == 200 and seq.isupper() and b"N" not in seq and len(set(seq)) == 4:
            got[g] += 1
            ctrl.append(row(f"CTRL_{g}_{got[g]:04d}", "control", "SINGLE_COPY", c, s, s + 200, role="K1",
                            note="uppercase (not soft-masked) random window; single-copy status decided by the screen"))
    write_table("CONTROLS_S9", ctrl)
    log(f"controls: {got} in {tries} tries")


def load_set(name):
    return nkmer.TargetSet.from_tsv(os.path.join(TDIR, name + ".tsv"), reference=CFG["reference"])


def cmd_reference(only=None):
    cache = CFG["cache_dir"]
    hap = CFG["haplotypes"]
    res = os.path.join(OUT, "reference_side")
    os.makedirs(res, exist_ok=True)
    timing = []
    t0 = time.time()
    sha = core.sha256_file(CFG["reference"], memo_dir=cache)
    timing.append(("sha256 of the reference", time.time() - t0))
    log("reference sha256", sha, "approved", CFG["reference_sha256"], "match" if sha == CFG["reference_sha256"] else "MISMATCH")
    if sha != CFG["reference_sha256"]:
        sys.exit("the reference on disk is not the approved file: stop")
    names = [s for s in SETS if not only or s in only]
    t0 = time.time()
    sets, allk = {}, []
    for n in names:
        sets[n] = load_set(n)
        ks = [core.kmers_of(t.sequence, K)[0] for t in sets[n] if t.target_type != "context"]
        allk.append(np.unique(np.concatenate(ks)))
        log(f"{n}: {len(sets[n]):,} rows, {allk[-1].size:,} distinct {K}-mers")
    union = np.unique(np.concatenate(allk))
    timing.append(("load target tables + enumerate k-mers", time.time() - t0))
    del allk
    t0 = time.time()
    _k, _c, _h, _ct, rep = reference_counts(union, K, CFG["reference"], cache, "pilot_5S_miR430_union", log=log)
    timing.append((f"ONE reference pass ({rep.n_counted:,} k-mers counted, {rep.n_from_cache:,} from cache)", time.time() - t0))
    log(rep.line())
    del union, _k, _c, _h
    summary = []
    for n in names:
        t0 = time.time()
        cat = nkmer.discover(sets[n], k=K, reference=CFG["reference"], cache_dir=cache, haplotypes=hap, background="own",
                             approved_reference_sha256=CFG["reference_sha256"], near_match=False, log=log)
        cat.write(os.path.join(res, n), occurrences=False)
        timing.append((f"discover {n} (cache: counted {cat.cache_reports[0].n_counted:,})", time.time() - t0))
        m = cat.markers
        row_ = dict(set=n, panel_version=cat.panel_version, n_targets=cat.manifest["n_targets"], n_candidate_kmers=len(m))
        row_.update({f"status_{k_}": v for k_, v in cat.manifest["status_counts"].items()})
        if "haplotype_label" in m:
            row_.update({f"label_{k_}": int(v) for k_, v in m.haplotype_label.value_counts().items()})
        summary.append(row_)
        if n == "MIR430_S0_array":
            compare_mir430(cat, res)
        if n.startswith("5S_S5_"):
            compare_5S(cat, n[-3:], res)
        del cat
    pd.DataFrame(summary).to_csv(os.path.join(res, "SUMMARY_sets.tsv"), sep="\t", index=False, lineterminator="\n")
    pd.DataFrame(timing, columns=["step", "seconds"]).round(1).to_csv(os.path.join(res, "TIMING.tsv"), sep="\t", index=False, lineterminator="\n")
    print(pd.DataFrame(summary).fillna(0).to_string(index=False))
    print(pd.DataFrame(timing, columns=["step", "seconds"]).round(1).to_string(index=False))


def compare_mir430(cat, res):
    """k-mer by k-mer against the W25 pilot panel (old Gar reference v1.0, jellyfish counts)."""
    a = pd.read_csv(CFG["mir430_pilot_array_kmers"], sep="\t")
    p = pd.read_csv(CFG["mir430_pilot_final_panel"], sep="\t")
    p = p[p.set == "panel"]
    a["pilot_panel"] = a.kmer.isin(set(p.kmer))
    m = cat.markers
    gar = m[m.anchor_target == "MIR430_array_Gar"].set_index("kmer")
    j = a.join(gar[["target_occurrences", "ref_count@Gar", "ref_count@Mac", "off_target@Gar", "off_target", "status", "haplotype_label"]],
               on="kmer")
    j["engine_candidate"] = j.status.notna()
    j["engine_specific_Gar_background"] = j["off_target@Gar"].eq(0)
    j["same_array_count"] = j.target_occurrences.eq(j.array_count)
    rows = []
    for cls, x in list(j.groupby("class")) + [("all", j)]:
        rows.append(dict(pilot_class=cls, pilot_array_kmers=len(x), pilot_panel=int(x.pilot_panel.sum()),
                         engine_candidates=int(x.engine_candidate.sum()), same_array_count=int(x.same_array_count.sum()),
                         engine_specific_Gar=int(x.engine_specific_Gar_background.sum()),
                         both=int((x.pilot_panel & x.engine_specific_Gar_background).sum()),
                         pilot_only=int((x.pilot_panel & ~x.engine_specific_Gar_background).sum()),
                         engine_only=int((~x.pilot_panel & x.engine_specific_Gar_background).sum()),
                         panel_words_also_in_Mac=int((x.pilot_panel & (x["ref_count@Mac"] > 0)).sum())))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(res, "COMPARE_miR430_array_vs_W25_pilot_panel.tsv"), sep="\t", index=False, lineterminator="\n")
    print(t.to_string(index=False))
    extra = int((~gar.index.isin(set(a.kmer))).sum())
    log(f"engine Gar array k-mers not in the pilot table: {extra}; pilot k-mers not in the engine: {int((~j.engine_candidate).sum())}")


def compare_5S(cat, g, res):
    """Per category against lane L01 (REPORT_5S_context_separability_2026-11-28, section 0, k = 31, scheme P)."""
    prior = pd.DataFrame(CFG["5S_L01_prior"])
    prior = prior[prior.genome == g].set_index("category")
    m = cat.markers
    r = cat.resolvability
    r = r[r.level == "family"].copy()
    excl = m[m["group@family"] != ""].groupby("group@family").size()
    rows = []
    for x in r.itertuples():
        c = x.group.split(":", 1)[1]
        pr = prior.loc[c] if c in prior.index else None
        rows.append(dict(genome=g, category=c, copies_engine=x.n_members, copies_L01=None if pr is None else int(pr.copies),
                         candidate_kmers_engine=x.n_candidate_kmers,
                         exclusive_kmers_engine=int(excl.get(x.group, 0)), exclusive_kmers_L01=None if pr is None else int(pr.exclusive_all),
                         L01_exclusive_with_offtarget_hits=None if pr is None else int(pr.offtarget_markers),
                         specific_engine_offtarget0_own_haplotype=x.n_specific,
                         pct_copies_with_specific_engine=round(100 * x.n_members_with_specific / max(1, x.n_members), 1),
                         pct_copies_with_exclusive_L01=None if pr is None else float(pr.pct_copies_ge1),
                         n_tracts=x.n_tracts_specific, n_regions=x.n_regions_specific, status=x.status))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(res, f"COMPARE_5S_{g}_vs_L01.tsv"), sep="\t", index=False, lineterminator="\n")
    print(t.to_string(index=False))


def cmd_reads(go=False):
    plan = f"""READ-COUNT SIDE OF THE PILOT: PREPARED, NOT RUN.
Waits for (1) the coordinator's go, (2) a reader on the real files: the 30 cohort files are CRAM
({CFG['cohort_cram_dir']}); this engine reads BAM / FASTQ only. Approved route needed: Galaxy (samtools fastq -F 0x900),
or samtools under WSL with the author's go, giving one FASTQ(.gz) or BAM per fish.
Then, per fish (no remapping; all primary reads, mapped and unmapped; duplicates kept = the W25 rule):
  python ..\\nkmer_cli.py dosage --targets <merged table: MIR430_S1 + S2 + S3 or 5S_S5_Gar, + CONTROLS_S9> \\
      --background Gar --reads <FISH>=<fish.fastq.gz>  [--min-base-quality 0 = pilot policy]
  (reference, sha256, haplotypes, cache: nkmer_paths.json; the panel version is written in every cache batch)
Expected comparison (file COMPARE_reads_vs_W25_30fish.tsv, to be written by this command):
  per fish: control depth vs W25 control_depth (median 5.8, range 4.3-12.8);
            hairpins from junction markers vs W25 hairpins_junction (median 740, range 206-1386);
            hairpins from hairpin markers vs W25 hairpins_hairpin (median 992); units vs W25 units_spacer (median 262);
            correlation over fish with each W25 column (W25: junction vs spacer r = 0.89).
  prior table: {CFG['mir430_pilot_30fish']}
  5S: no prior read counts exist (lane L04 not run); the 5S rows are a first measurement, assembly stays primary.
"""
    print(plan)
    if go:
        sys.exit("--go given, but no BAM / FASTQ route for the CRAMs is configured in pilot_inputs.json: nothing was counted")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "targets":
        cmd_targets()
    elif cmd == "reference":
        cmd_reference(sys.argv[2:] or None)
    elif cmd == "reads":
        cmd_reads("--go" in sys.argv)
    else:
        print(__doc__)
