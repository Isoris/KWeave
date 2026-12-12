"""Lane WL70 (2026-12-07): controls C11-C19 from STORED counts and tables, then the gate of every fish x policy x target.
No CRAM / BAM / FASTQ is read, no WSL call. Inputs are opened read-only; every output goes under the lane folder.

  python -B wl70_gate_c11_c19.py reference     C15 / C16 / C17 per family catalogue + C18 filter record  (once)
  python -B wl70_gate_c11_c19.py fish [--fish F]   C11-C14 tables + ledger + gate per fish (resumes: a finished fish is skipped)
  python -B wl70_gate_c11_c19.py tables        GATE_per_fish_x_control tables, summaries, reportable-estimate counts
  python -B wl70_gate_c11_c19.py states        result state per fish x target (DOSAGE_ESTIMATED / LOW_SIGNAL / NOT_FOUND / NOT_TESTABLE), original policy
  python -B wl70_gate_c11_c19.py verify        C03 / C04 / C05 cells of two fish recomputed from the counts against the stored gate.tsv

Words: every number is a k-mer dosage ESTIMATE, not a copy number.
"""
# ##########################################################################################################################
# MRB063 - METHOD UNDER REVIEW (verify pass of 12 Dec 2026): FAMILY MEMBERSHIP BY DESCRIPTION LABEL. U1B_FAMILY (below) joins
# the U1b depth rows to the panel family ids through the description text of their `gene_family` column (depth_rows()).
# This sets the C11 / C12 depth rows of the gate. Not rewritten here; no gate number is changed. Outputs written with this
# rule: D:\_WL_KWeave_engine_gate_C11_C19_2026-12-07\out_v2 (fish/*/C11*, C12*) and RESULTS_v2 (GATE tables, C11 / C12 rows).
# ##########################################################################################################################
from __future__ import annotations

import warnings as _warnings
_MRB063 = ("family membership by description label: MRB063, method under review (wl70_gate_c11_c19.py joins U1b depth rows "
           "to panel families by description text)")
_warnings.warn(_MRB063, UserWarning, stacklevel=1)
print("WARNING " + _MRB063, file=__import__("sys").stderr)

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import psutil  # noqa: E402

from nkmer import gate, gate_controls as GC  # noqa: E402
from nkmer.settings import Settings  # noqa: E402

LANE = r"D:\_WL_KWeave_engine_gate_C11_C19_2026-12-07"
VERSION = "v2"                # v1 (RESULTS\\, out\\) is kept as written on 7 Dec before the verify-defeat round; v2 never overwrites it
OUT = os.path.join(LANE, "out_v2")
OUT_V1 = os.path.join(LANE, "out")
REFSIDE = os.path.join(OUT, "reference_side")
FISHOUT = os.path.join(OUT, "fish")
RESULTS = os.path.join(LANE, "RESULTS_v2")
DATE = "2026-12-07_v2"
# Decided allow-lists (coordinator, 7 Dec 2026), applied ONLY through gate.gate_table / Settings.gate_allow_not_tested.
# An allow-list entry covers NOT_TESTED only: the engine never forgives a FAIL_RULE.
ALLOW = {"C19": "decision WL70-Q4a-C19-allowlist: C19 allow-listed for fish without long reads (all 56 cohort fish)",
         "C13": "decision WL70-Q3-C13-scope: region-versus-full parity applies to region-mode rows; these rows are full decode"}
# 8 Dec 2026: author decision WL70-Q2-C11-third-column ("accept the two columns for C11"). gate_controls.mapq_status now gives RUN for
# k-mer rows with the two stored MAPQ columns, so C11 passes in call_gate itself. The what-if column is kept for comparison with the
# tables of 7 Dec (it was written before the decision); after a rerun it equals call_gate wherever C11 was the difference.
ALLOW_IF_C11 = dict(ALLOW, C11="decision WL70-Q2-C11-third-column (8 Dec 2026): C11 accepted with the two MAPQ columns of the stored groups")
C13_REASON = ("{definition}: parity applies to region-mode rows; this row is full decode (decision WL70-Q3-C13-scope). Region-store finding "
              "of the three fish with a region extract: C13_region_store_parity_finding table")
COHORT = r"D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\cohort_run_v102_2026-12-01"
PANELS = os.path.join(COHORT, "panels")
STORES = {"cohort30_2026-12-01": os.path.join(COHORT, "fish"),
          "CC_tier1_2026-12-05": r"E:\_WL_CC_kmer_copynumber_CRAM_2026-12-05\work\fish"}
SHA102 = "38af451986484af928a2e85324e20c4b593330fcb138d913f3023cea8c9d8dd4"
ASSEMBLY = "fClaHyb v1.0.2 (GarMac; panels and controls screened on it; reads aligned to the Gar v1.0 frame, full decode)"
F07B = r"D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\F-C07b_2026-11-30"
PARITY_TSV = os.path.join(F07B, "region_parity", "REGION_PARITY_three_fish.tsv")
K6_TSV = os.path.join(F07B, "I_miR430_depth_K6_region_reads.tsv")
BUSCO_RECORD = os.path.join(F07B, "I_control_set_BUSCO_gene_subset_record.json")
U1B_TSV = r"F:\data\manuscript_ready\_figure_upgrades_2026-11-26\U1b_SD_panelE_WGS\RESULTS\WGS_cluster_copy_estimates_30fish_2026-11-27.tsv"
W25_DEPTH_TSV = r"F:\data\manuscript_ready\_worklines_2026-11-26\W25_miR430_blocks\RESULTS\MIR430_COPY_NUMBER_30fish.tsv"
U1B_FAMILY = {"c-type lectin domain": "C_type_lectin", "hatching enzyme 2-like": "hatching_enzyme_2_like", "aerolysin-like": "aerolysin_like",
              "histone h2b-like": "histone_H2B_like", "trace amine-associated receptor": "TAAR",
              "extracellular calcium-sensing receptor-like": "CaSR_like"}
FAMILIES = ["TRIM16_like_LG02_LG08", "C_type_lectin", "hatching_enzyme_2_like", "aerolysin_like", "histone_H2B_like", "TAAR", "CaSR_like"]
QS = (0, 20)
MIN_FREE_MB = 300
KW = dict(sep="\t", index=False, lineterminator="\n")
MQ_LABEL = {"all": "MAPQ0_included", "ge20": "MAPQ20_or_more"}
C19_REASON = ("no long reads exist for this fish (cohort short-read CRAM only); the F1 long-read check itself was not run: no k = 31 "
              "count of the panel words in the F1 HiFi / ONT reads exists locally {missing runtime dependency: F1 long-read pass, "
              "gated, pilot\\c19_f1_longread_pass.py}")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def wait_memory(what, checks=6):
    """psutil check before a heavier step: bounded wait (5 x 60 s), then stop. Nothing is killed."""
    for i in range(checks):
        mb = psutil.virtual_memory().available / 1e6
        if mb >= MIN_FREE_MB:
            return mb
        log(f"{what}: {mb:.0f} MB available (< {MIN_FREE_MB}); waiting 60 s ({i + 1} of {checks})")
        time.sleep(60)
    sys.exit(f"STOP: memory stayed under {MIN_FREE_MB} MB before {what}; rerun later (the step resumes)")


def policies():
    out = []
    for q in QS:
        for dup in ("included", "excluded"):
            for mq in ("all", "ge20"):
                groups = [g for g in ("N_lo", "N_hi", "D_lo", "D_hi") if (dup == "included" or g[0] == "N") and (mq == "all" or g.endswith("hi"))]
                out.append((q, dup, mq, groups, f"minQ={q}|duplicates {dup}|MAPQ {'all (0 included)' if mq == 'all' else '>= 20 only'}"))
    return out


def fish_table():
    rows, seen = [], set()
    for store, root in STORES.items():
        for f in sorted(os.listdir(root)):
            d = os.path.join(root, f)
            if "_head" in f or f in seen or not os.path.isdir(d):
                continue
            ok = all(os.path.exists(os.path.join(d, x)) for x in ("RUN_META.json", "DRIVER_OK.json", "estimates.tsv", "gate.tsv"))
            try:
                meta = json.load(open(os.path.join(d, "RUN_META.json")))
            except (OSError, ValueError):
                meta = {}
            rows.append(dict(fish=f, store=store, folder=d, complete=bool(ok and meta.get("complete")), words_hash=meta.get("words_hash", ""),
                             records=meta.get("records", np.nan)))
            seen.add(f)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ reference side
def lineage_of(i, _r):
    return {"Gar": "C_gariepinus_haplotype", "Mac": "C_macrocephalus_haplotype"}.get(i.split("|")[1], "")


def locus_of(_i, r):
    return str(r.contig)


def cmd_reference():
    os.makedirs(REFSIDE, exist_ok=True)
    man = json.load(open(os.path.join(PANELS, "PANELS_manifest.json")))
    summ = []
    for fid in FAMILIES:
        done = os.path.join(REFSIDE, f"C17_leave_lineage_out_{fid}.tsv")
        if os.path.exists(done):
            log(fid, "hold-out tables exist (skipped)")
            continue
        wait_memory(f"catalogue {fid}")
        t0 = time.time()
        cat = GC.StoredCatalogue.from_dir(os.path.join(PANELS, fid), unit_level="copy",
                                          extra_levels={"lineage": lineage_of, "locus": locus_of},
                                          level_order=("family", "lineage", "locus", "copy"))
        log(fid, f"catalogue from stored tables: {len(cat.markers):,} words, {len(cat.carriers)} copies, {cat._arrays['inc_m'].size:,} incidence rows ({time.time() - t0:.0f} s)")
        c15 = GC.leave_copy_out_table(cat, "family")
        c16a = GC.leave_group_out_table(cat, "family", holdout_level="locus")
        c16b = GC.leave_group_out_table(cat, "family", fraction=0.10, reps=3, seed=20261207)
        c16 = pd.concat([c16a, c16b], ignore_index=True)
        c17 = GC.leave_lineage_out_table(cat, "family", "lineage")
        for name, d in (("C15_leave_copy_out", c15), ("C16_leave_group_out", c16)):
            d.insert(0, "family", fid)
            d.to_csv(os.path.join(REFSIDE, f"{name}_{fid}.tsv"), **KW)
        c17.insert(0, "family", fid)
        c17.to_csv(done, **KW)
        log(fid, f"C15 {len(c15)} copies, C16 {len(c16)} rows, C17 {len(c17)} rows ({time.time() - t0:.0f} s)")
        del cat
    # C18: the recorded filters of every word set, recounted from the word table
    Wt = pd.read_pickle(os.path.join(PANELS, "WORD_ROLES.pkl"))[["word_class", "role"]]
    Wt = Wt[Wt.role.isin(["family_panel", "control", "NEG"])]
    pm = os.path.join(PANELS, "PANELS_manifest.json")
    src = f"{pm} (md5 {GC.md5_file(pm)})"
    sets = {}
    for fid in FAMILIES:
        info = man["families"][fid]
        rm = os.path.join(PANELS, fid, "run_manifest.json")
        r = json.load(open(rm))
        excl = "none applied" if not r.get("exclude_bed") and not r.get("exclude_fasta") else json.dumps(dict(bed=r.get("exclude_bed"), fasta=r.get("exclude_fasta")))
        acc = int(r["status_counts"].get("ACCEPT", 0))
        for cls, key in ((f"{fid}|Gar_words", "n_words_Gar_words"), (f"{fid}|Mac_only_words", "n_words_Mac_only_words")):
            rule = man["panel_rule"].split(";")
            sets[cls] = dict(role="family_panel", exclusion_mask=excl, n_words_recorded=info[key], filters=[
                dict(filter="candidate words: " + man["candidate_filter"], source=src, n_in=np.nan, n_kept=info["n_candidates"]),
                dict(filter="word status ACCEPT (discover(), background own; reject_flags homopolymer / low_complexity; off-target and competitor tolerance 0)",
                     source=f"{rm} (md5 {GC.md5_file(rm)})", n_in=info["n_candidates"], n_kept=acc),
                dict(filter="panel rule: " + (rule[1] if "Gar_words" in cls else rule[-1]).strip(), source=src, n_in=acc, n_kept=info[key])])
    nmir = int((Wt.word_class.str.startswith("miR430|")).sum())
    for cls in ("miR430|hairpin_words", "miR430|junction_words", "miR430|spacer_words"):
        n = int((Wt.word_class == cls).sum())
        sets[cls] = dict(role="family_panel", exclusion_mask="none applied", n_words_recorded=n, filters=[
            dict(filter=f"W25 final panel word (set = panel) kept when its Gar count on v1.0.2 equals the W25 array count; all classes: "
                        f"{man['families']['miR430']['n_panel_words']} in, {man['families']['miR430']['n_kept_v102']} kept ({nmir} in the word table)",
                 source=src, n_in=n, n_kept=n)])
    c = man["families"]["controls"]
    sets["W25_genome_unique_words_v1.0.2"] = dict(role="control", exclusion_mask="none applied", n_words_recorded=c["gar_count_1_on_v102"], filters=[
        dict(filter="W25 control word (genome-unique on Gar v1.0) kept when its Gar count on v1.0.2 is exactly 1", source=src,
             n_in=c["W25_controls"], n_kept=c["gar_count_1_on_v102"])])
    b = json.load(open(BUSCO_RECORD))
    mask = b["filters"]["Gar"]["layers"]["v1.0.2_masked_intervals"]["source"]
    sets["W25_controls_inside_BUSCO_miniprot_genes_v1.0.2"] = dict(role="control", exclusion_mask=mask, n_words_recorded=c["inside_busco_genes"], filters=[
        dict(filter="BUSCO single-copy genes placed once in both haplotypes, outside the v1.0.2 masked intervals (Gar)",
             source=f"{BUSCO_RECORD} (md5 {GC.md5_file(BUSCO_RECORD)})", n_in=b["filters"]["Gar"]["n_in"], n_kept=b["filters"]["Gar"]["n_kept"]),
        dict(filter="W25 control word inside one of these gene intervals and Gar count on v1.0.2 exactly 1", source=src,
             n_in=c["W25_controls"], n_kept=c["inside_busco_genes"])])
    sets["NEG-absent_words"] = dict(role="NEG", exclusion_mask="none applied", n_words_recorded=man["families"]["NEG"]["absent_on_v102"], filters=[
        dict(filter="random 31-mer not found in Gar v1.0, kept when not found in v1.0.2 on both haplotypes", source=src,
             n_in=man["families"]["NEG"]["n"], n_kept=man["families"]["NEG"]["absent_on_v102"])])
    rec = GC.filter_record(Wt, sets)
    rec.to_csv(os.path.join(REFSIDE, "C18_filter_record_control_sets_and_panels.tsv"), **KW)
    log("C18 record:", rec.drop_duplicates("word_class").record_state.value_counts().to_dict())


# ------------------------------------------------------------------------------------------------ depth rows (C11 / C12)
_DEPTH = {}


def depth_rows():
    """Depth estimates that exist on disk, in the schema of depth.estimate_depth (sample, target, estimator, mapq_policy,
    estimate, unit, n_units_reference, read_source, control_set, estimand). Nothing is recomputed."""
    if "d" in _DEPTH:
        return _DEPTH["d"]
    rows = []
    u = pd.read_csv(U1B_TSV, sep="\t", comment="#")
    u = u[u.gene_family.isin(U1B_FAMILY)]
    for r in u.itertuples():
        fid = U1B_FAMILY[r.gene_family]
        rows.append(dict(sample=r.sample, target=f"{fid}|Gar_words", estimator="U1b_bedcov_gene_sum",
                         mapq_policy={"q0": "MAPQ0_included", "q20": "MAPQ20_or_more"}[r.mapq], estimate=float(r.copies_genes),
                         unit="Gar assembled copy", n_units_reference=float(r.assembled_genes_Gar), read_source="U1b bedcov (reads placed on the Gar v1.0 frame; flags 0xD04 removed: duplicates excluded)",
                         control_set="200 single-copy proxy genes (median depth)", source=U1B_TSV,
                         estimand="Gar assembled copy equivalents by depth per haploid genome (U1b: sum over member genes of gene depth / background depth; no GC correction)"))
    w = pd.read_csv(W25_DEPTH_TSV, sep="\t", comment="#")
    for r in w.itertuples():
        for cls in ("hairpin", "junction"):
            rows.append(dict(sample=r.sample, target=f"miR430|{cls}_words", estimator="W25_depth_vs_genome", mapq_policy="MAPQ0_included",
                             estimate=float(r.copies_depth_vs_genome), unit="hairpin", n_units_reference=924.0,
                             read_source="W25 region extract (Gar v1.0 frame; -F 0x900, MAPQ not filtered, duplicates included)",
                             control_set="genome depth", source=W25_DEPTH_TSV,
                             estimand="hairpin equivalents by depth per haploid genome (W25: 924 assembled hairpins x array depth / genome depth; no GC correction)"))
    k6 = pd.read_csv(K6_TSV, sep="\t")
    for r in k6.itertuples():
        for cls in ("hairpin", "junction"):
            rows.append(dict(sample=r.sample, target=f"miR430|{cls}_words", estimator="K6_depth_coverage", mapq_policy=r.mapq_policy,
                             estimate=float(r.estimate), unit=r.unit, n_units_reference=float(r.n_units_reference),
                             read_source=f"{r.read_source} (engine K6, Gar v1.0 frame)", control_set=r.control_set, source=K6_TSV, estimand=r.estimand))
    _DEPTH["d"] = pd.DataFrame(rows)
    return _DEPTH["d"]


_PARITY = {}


def parity_table():
    if "p" not in _PARITY:
        _PARITY["p"] = pd.read_csv(PARITY_TSV, sep="\t")
    return _PARITY["p"]


_REF = {}


def reference_side():
    if not _REF:
        for fid in FAMILIES:
            _REF[fid] = {c: os.path.join(REFSIDE, f"{c}_{fid}.tsv") for c in ("C15_leave_copy_out", "C16_leave_group_out", "C17_leave_lineage_out")}
            for c, p in list(_REF[fid].items()):
                _REF[fid][c] = (p, pd.read_csv(p, sep="\t") if os.path.exists(p) and os.path.getsize(p) > 2 else pd.DataFrame())
        _REF["C18"] = pd.read_csv(os.path.join(REFSIDE, "C18_filter_record_control_sets_and_panels.tsv"), sep="\t")
    return _REF


# ------------------------------------------------------------------------------------------------ per fish
def load_counts(d, q, groups):
    return sum(np.load(os.path.join(d, f"counts_{g}_q{q}.npy")).astype(np.int64) for g in groups)


def do_fish(fish, folder, store, roles):
    out = os.path.join(FISHOUT, fish)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    E = pd.read_csv(os.path.join(folder, "estimates.tsv"), sep="\t", low_memory=False,
                    usecols=["sample", "target", "control_set", "estimator", "estimate", "unit", "n_units_reference", "estimand", "policy",
                             "min_base_quality", "duplicates", "mapq", "read_source", "status"])
    G0 = pd.read_csv(os.path.join(folder, "gate.tsv"), sep="\t", dtype=str, keep_default_na=False)
    targets = list(pd.unique(E.target))
    D = depth_rows()
    D = D[D["sample"] == fish]
    R = reference_side()
    ctl, negw = roles["ctl"], roles["neg"]
    # C11: k-mer estimates (two MAPQ columns in the stored groups) and depth estimates (as stored) side by side
    k = E.assign(method="K2-type k-mer", mapq_column=E.mapq.map(MQ_LABEL), min_base_quality=E.min_base_quality.astype(str))
    dd = D.assign(method="K6-type depth", min_base_quality="(as in read_source)", duplicates="(as in read_source)", mapq_column=D.mapq_policy) if len(D) else pd.DataFrame()
    cols = ["sample", "target", "method", "estimator", "control_set", "min_base_quality", "duplicates", "mapq_column", "estimate"]
    c11 = GC.mapq_side_by_side(pd.concat([k[cols], dd[cols]] if len(dd) else [k[cols]], ignore_index=True))
    c11.to_csv(os.path.join(out, "C11_MAPQ_side_by_side.tsv"), **KW)
    c11_state = {t: GC.mapq_status(c11, targets=[t]) for t in targets}
    c12_long, c12_comp, c14_tabs, gates = [], [], [], []
    for q, dup, mq, groups, pol in policies():
        ep = E[E.policy == pol]
        # C12: one table, k-mer rows of this policy + the depth rows on disk (pair = same MAPQ column)
        pairs = [("ratio_of_sums", de, MQ_LABEL[mq]) for de in pd.unique(D.estimator)] if len(D) else []
        c12_reason = {}
        c12_ok = {t: False for t in targets}
        for cs, ek in ep.groupby("control_set"):
            lg, cp, why = GC.kmer_depth_one_table(ek, D, pairs)
            for t, w in why.items():
                c12_reason[t] = w
            if len(cp):
                cp.insert(0, "policy", pol)
                cp.insert(1, "control_set_kmer", cs)
                c12_comp.append(cp)
                for t in pd.unique(cp.target):
                    if t not in why:
                        c12_ok[t] = True
            if len(lg):
                lg.insert(0, "policy_of_kmer_rows", pol)
                c12_long.append(lg[lg.method_type == "K2-type k-mer"])
        # C14: composite spikes from this fish's control-word counts (all-MAPQ policies only)
        c14_cells, c14_nt = [], None
        v1 = os.path.join(OUT_V1, "fish", fish, "C14_POS_composite_spikes.tsv")
        if mq == "all" and os.path.exists(v1):
            # same seed, tolerance, counts and code path as v1 (md5 of the stores unchanged): the v1 cell values are read, not redrawn
            t1 = pd.read_csv(v1, sep="\t")
            t1 = t1[t1.policy == pol]
            assert len(t1) == 14 and (t1.rel_tol == GC.SPIKE_REL_TOL).all() and (t1.seed == 20261207).all(), "v1 C14 table is not the same design"
            c14_cells = [dict(cell=f"{r.control_set}|POS-spike_x{int(r.copy_number_planted)}", value=float(r.share_within_tolerance)) for r in t1.itertuples()]
            c14_tabs.append(t1.assign(sensitivity=GC.SPIKE_SENSITIVITY, values_from=v1))
        elif mq == "all":
            c = load_counts(folder, q, groups)
            for name, g in ctl.items():
                grp = g.group.to_numpy() if "BUSCO" in name else None
                cells, tab = GC.composite_spike_cells(g.gc_count.to_numpy(), c[g.union_index.to_numpy()].astype(float), grp,
                                                      control_set=name, sample=fish, policy=pol)
                if isinstance(cells, GC.NotTested):
                    c14_nt = cells
                else:
                    c14_cells += cells
                    c14_tabs.append(tab)
            del c
        else:
            c14_nt = GC.NotTested("composite spikes are sums of single-copy control-word counts: they cannot show the reads that a "
                                  "MAPQ >= 20 filter removes at multi-copy loci, so no spike at known copy number exists for this policy {definition}")
        g0 = G0[G0.policy == pol].set_index("control_id")
        for t in targets:
            fam = t.split("|")[0]
            led = gate.ControlLedger(fish, t, real_fish=True)
            led.bind_reference(SHA102, SHA102, ASSEMBLY)
            for cid in [f"C{i:02d}" for i in range(1, 11)]:
                r = g0.loc[cid]
                led.rows[cid] = dict(status=r.status, where=os.path.join(folder, "gate.tsv") + " | " + r["where"], summary=r.summary, reason=r.reason,
                                     result=r.result, n_cells=int(r.n_cells or 0), cells=r.cells)
            s = c11_state[t]
            if isinstance(s, GC.NotTested):
                led.not_tested("C11", s.reason + "; the columns that exist are in " + os.path.join(out, "C11_MAPQ_side_by_side.tsv"))
            else:
                led.run("C11", os.path.join(out, "C11_MAPQ_side_by_side.tsv"), s[1])
            if c12_ok.get(t):
                led.run("C12", os.path.join(out, "C12_kmer_and_depth_one_table.tsv"), "k-mer and depth rows of this target in one table; like units; ratio and difference per pair; " + GC.C12_PAIR_MATCHING)
            else:
                led.not_tested("C12", c12_reason.get(t, "no depth estimate for this fish and target {missing runtime dependency}"))
            led.not_tested("C13", C13_REASON)
            if c14_nt is not None:
                led.not_tested("C14", c14_nt.reason)
            else:
                led.run("C14", os.path.join(out, "C14_POS_composite_spikes.tsv"),
                        "POS- composite spikes at known copy number: sums of this fish's held-out single-copy control-word counts, estimated by panel_dosage; "
                        "detects estimator bias >= 14-16 %, saturation, offsets; not bias <= 10 %, GC-model errors, upstream mapping / MAPQ loss",
                        cells=c14_cells)
            for cid, key, what in (("C15", "C15_leave_copy_out", "leave-copy-out"), ("C16", "C16_leave_group_out", "leave-group-out"),
                                   ("C17", "C17_leave_lineage_out", "leave-lineage-out")):
                if fam not in R:
                    led.not_tested(cid, f"{what}: the W25 miR-430 word list has no copy-incidence table on v1.0.2 (words with a multiplicity only) "
                                        "{missing runtime dependency: copy-level catalogue of the miR-430 panel}")
                    continue
                p, tab = R[fam][key]
                s = GC.holdout_status(tab, what)
                if isinstance(s, GC.NotTested):
                    led.not_tested(cid, s.reason)
                else:
                    led.run(cid, p, s[1] + " (reference side, family catalogue of this panel; coverage only, not specificity: single-family catalogue)")
            s = GC.check_filter_record(R["C18"], [t] + list(ctl) + ["NEG-absent_words"])
            if isinstance(s, GC.NotTested):
                led.not_tested("C18", s.reason)
            else:
                led.run("C18", os.path.join(REFSIDE, "C18_filter_record_control_sets_and_panels.tsv"), s[1])
            led.not_tested("C19", C19_REASON)
            gt, _f = gate.gate_table(led, settings=Settings(gate_allow_not_tested=dict(ALLOW)))      # the decided gate
            strict, _f = gate.gate_table(led, allow_not_tested={})
            wi, _f = gate.gate_table(led, allow_not_tested=ALLOW_IF_C11)
            gt["call_gate_no_allow_list"] = strict.call_gate.iloc[0]
            gt["call_gate_what_if_C11_two_columns_accepted"] = wi.call_gate.iloc[0]
            gt["policy"], gt["store"] = pol, store
            gates.append(gt)
    pd.concat(gates, ignore_index=True).to_csv(os.path.join(out, "gate_C01_C19.tsv"), **KW)
    if c12_comp:
        long = pd.concat(c12_long + [D.assign(method_type="K6-type depth")], ignore_index=True, sort=False)
        long.to_csv(os.path.join(out, "C12_kmer_and_depth_one_table.tsv"), **KW)
        pd.concat(c12_comp, ignore_index=True).to_csv(os.path.join(out, "C12_kmer_vs_depth_pairs.tsv"), **KW)
    if c14_tabs:
        pd.concat(c14_tabs, ignore_index=True).to_csv(os.path.join(out, "C14_POS_composite_spikes.tsv"), **KW)
    P = parity_table()
    P = P[P["sample"] == fish]
    if len(P):
        rows = []
        for pol_, g in P.groupby("policy"):
            for c in GC.parity_cells(g):
                ok, txt = gate._cell_pass("parity", c)
                rows.append(dict(sample=fish, policy=pol_, is_gate_policy=pol_ in {f"minQ={q_}|duplicates {d_}" for q_ in QS for d_ in ("included", "excluded")},
                                 **c, cell_result_under_parity_rule="PASS" if ok else "FAIL", rule=txt,
                                 scope="finding about the REGION STORE of 30 Nov (regions+unmapped against full decode); not a gate cell of the full-decode rows (WL70-Q3-C13-scope)"))
        pd.DataFrame(rows).to_csv(os.path.join(out, "C13_region_store_parity_finding.tsv"), **KW)
    json.dump(dict(fish=fish, store=store, seconds=round(time.time() - t0, 1), finished=time.strftime("%Y-%m-%d %H:%M:%S")),
              open(os.path.join(out, "DONE.json"), "w"))
    log(fish, f"done in {time.time() - t0:.0f} s")


def cmd_fish(only=""):
    os.makedirs(FISHOUT, exist_ok=True)
    T = fish_table()
    T.to_csv(os.path.join(OUT, "FISH_STORES.tsv"), **KW)
    Wt = pd.read_pickle(os.path.join(PANELS, "WORD_ROLES.pkl"))
    roles = dict(ctl={n: g.reset_index(drop=True) for n, g in Wt[Wt.role == "control"].groupby("word_class")}, neg=Wt[Wt.role == "NEG"])
    man = json.load(open(os.path.join(PANELS, "PANELS_manifest.json")))
    del Wt
    for r in T.itertuples():
        if only and r.fish != only:
            continue
        if not r.complete or r.words_hash != man["union_hash"]:
            log(r.fish, "SKIPPED: store not complete or counted on another word list")
            continue
        if os.path.exists(os.path.join(FISHOUT, r.fish, "DONE.json")) and not only:
            continue
        wait_memory(r.fish)
        do_fish(r.fish, r.folder, r.store, roles)


# ------------------------------------------------------------------------------------------------ tables
CIDS = [f"C{i:02d}" for i in range(1, 20)]
ORIGINAL = "minQ=0|duplicates included|MAPQ all (0 included)"
GATES = {"call_gate": "DECIDED gate: engine gate_table with Settings.gate_allow_not_tested = C19 (WL70-Q4a-C19-allowlist) + C13 (WL70-Q3-C13-scope)",
         "call_gate_no_allow_list": "engine default (empty allow-list), for reference",
         "call_gate_what_if_C11_two_columns_accepted": "the decided allow-list + C11 two columns (what-if on 7 Dec; decided 8 Dec, WL70-Q2-C11-third-column)"}


def collapse(states):
    u = pd.Series(list(states)).value_counts()
    return u.index[0] if len(u) == 1 else "MIXED: " + ", ".join(f"{k} {v}" for k, v in u.items())


def cmd_tables():
    import glob
    os.makedirs(RESULTS, exist_ok=True)
    T = fish_table()
    allg = []
    for r in T.itertuples():
        p = os.path.join(FISHOUT, r.fish, "gate_C01_C19.tsv")
        if not os.path.exists(p):
            log(r.fish, "no gate table (fish step not done)")
            continue
        allg.append(pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False,
                                usecols=["sample", "target", "control_id", "status", "result", "reason", "summary", "n_cells", "gate_state",
                                         "allowed_not_tested_reason", "call_gate", "call_gate_no_allow_list",
                                         "call_gate_what_if_C11_two_columns_accepted", "policy", "store"]))
    G = pd.concat(allg, ignore_index=True)
    G["family"] = G.target.str.split("|").str[0]
    G.to_csv(os.path.join(RESULTS, f"GATE_long_fish_x_policy_x_target_x_control_{DATE}.tsv"), **KW)
    log(f"gate rows {len(G):,}; fish {G['sample'].nunique()}")
    O = G[G.policy == ORIGINAL]
    O.groupby(["store", "sample", "control_id"]).gate_state.agg(collapse).unstack("control_id")[CIDS].reset_index().to_csv(
        os.path.join(RESULTS, f"GATE_per_fish_x_control_original_policy_{DATE}.tsv"), **KW)
    O.groupby(["store", "sample", "family", "control_id"]).gate_state.agg(collapse).unstack("control_id")[CIDS].reset_index().to_csv(
        os.path.join(RESULTS, f"GATE_per_fish_x_family_x_control_original_policy_{DATE}.tsv"), **KW)
    G.groupby(["store", "sample", "control_id"]).gate_state.agg(collapse).unstack("control_id")[CIDS].reset_index().to_csv(
        os.path.join(RESULTS, f"GATE_per_fish_x_control_all_8_policies_{DATE}.tsv"), **KW)
    G.groupby(["control_id", "policy", "family", "gate_state"]).agg(n_fish=("sample", "nunique"), n_calls=("sample", "size")).reset_index().to_csv(
        os.path.join(RESULTS, f"GATE_summary_control_x_policy_x_family_{DATE}.tsv"), **KW)
    s2 = G.groupby(["control_id", "gate_state"]).agg(n_fish=("sample", "nunique"), n_calls=("sample", "size")).reset_index()
    s2["n_calls_total"] = len(G) // 19
    s2.to_csv(os.path.join(RESULTS, f"GATE_summary_control_x_state_{DATE}.tsv"), **KW)
    # one row per call; every call-gate column was written by gate.gate_table in the fish step (no rule is applied here)
    key = ["store", "sample", "family", "target", "policy"]
    calls = G.drop_duplicates(key)[key + list(GATES)].reset_index(drop=True)
    W = G.pivot(index=key, columns="control_id", values="gate_state")[CIDS]
    fc = pd.Series(["; ".join(f"{c} {v}" for c, v in zip(CIDS, row) if str(v).startswith("FAIL")) for row in W.to_numpy()], index=W.index, name="failing_controls_decided_gate")
    calls = calls.merge(fc.reset_index(), on=key)
    calls.to_csv(os.path.join(RESULTS, f"GATE_call_per_fish_x_target_x_policy_{DATE}.tsv"), **KW)
    rows = []
    for col, txt in GATES.items():
        p = calls[calls[col] == "PASS"]
        rows.append(dict(gate=col, definition=txt, n_calls=len(calls), n_calls_pass=len(p), n_fish_with_a_pass=p["sample"].nunique(),
                         n_fish_target_pairs_pass=len(p.drop_duplicates(["sample", "target"])),
                         targets_pass="; ".join(f"{t} ({n} fish)" for t, n in p.groupby("target")["sample"].nunique().items()),
                         policies_pass="; ".join(sorted(pd.unique(p.policy))), n_estimate_rows=len(p) * 6,
                         note="estimate rows = calls x 2 control sets x 3 estimators (estimates.tsv of the stores)"))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(RESULTS, f"GATE_reportable_estimates_decided_gate_and_what_if_{DATE}.tsv"), **KW)
    print(R[["gate", "n_calls", "n_calls_pass", "n_fish_with_a_pass", "n_fish_target_pairs_pass", "n_estimate_rows"]].to_string(index=False))
    print(s2.to_string(index=False))
    for pat, name in (("C11_MAPQ_side_by_side.tsv", "C11_MAPQ_side_by_side_all_fish"), ("C12_kmer_vs_depth_pairs.tsv", "C12_kmer_vs_depth_pairs_all_fish"),
                      ("C13_region_store_parity_finding.tsv", "C13_region_store_parity_finding_three_fish"),
                      ("C14_POS_composite_spikes.tsv", "C14_POS_composite_spikes_all_fish")):
        fs = sorted(glob.glob(os.path.join(FISHOUT, "*", pat)))
        A = pd.concat([pd.read_csv(f, sep="\t") for f in fs], ignore_index=True)
        A.to_csv(os.path.join(RESULTS, f"{name}_{DATE}.tsv"), **KW)
        if name.startswith("C12"):
            z = A[A.pair_flag.fillna("") != ""]
            z.groupby(["sample", "target", "pair", "pair_flag"]).agg(n_rows=("kmer", "size"), kmer_min=("kmer", "min"), kmer_max=("kmer", "max"),
                                                                      depth=("depth", "max")).reset_index().to_csv(
                os.path.join(RESULTS, f"C12_zero_depth_pairs_{DATE}.tsv"), **KW)


# ------------------------------------------------------------------------------------------------ verify C01-C10 carry-over
def cmd_verify(fishes=("CGA315", "CGA046")):
    """C03 / C04 / C05 cell values recomputed from the stored counts (engine functions) against the stored gate.tsv."""
    from nkmer.controlsets import neg_control_rows, neg_absent_row
    T = fish_table().set_index("fish")
    Wt = pd.read_pickle(os.path.join(PANELS, "WORD_ROLES.pkl"))
    ctl = {n: g.reset_index(drop=True) for n, g in Wt[Wt.role == "control"].groupby("word_class")}
    negw = Wt[Wt.role == "NEG"]
    del Wt
    rows = []
    for fish in fishes:
        folder = T.loc[fish, "folder"]
        G0 = pd.read_csv(os.path.join(folder, "gate.tsv"), sep="\t", dtype=str, keep_default_na=False)
        for q, dup, mq, groups, pol in policies():
            c = load_counts(folder, q, groups)
            led = gate.ControlLedger(fish, "verify")
            c03, c04 = [], []
            for name, g in ctl.items():
                grp = g.group.to_numpy() if "BUSCO" in name else None
                cv = c[g.union_index.to_numpy()].astype(float)
                s = neg_control_rows(g.gc_count.to_numpy(), cv, fish, name, 5, grp, "class_trimmed_mean", 20261130)
                h = neg_control_rows(g.gc_count.to_numpy(), cv, fish, name, 2, grp, "class_trimmed_mean", 20261131)
                h["target"] = h.target.str.replace("NEG-control_split_part", "NEG-heldout_half_", regex=False)
                c03 += [dict(cell=f"{name}|{r.target}", value=r.estimate) for r in s.itertuples()]
                c04 += [dict(cell=f"{name}|{r.target}", value=r.estimate) for r in h.itertuples()]
            a = neg_absent_row(c[negw.union_index.to_numpy()].astype(float), fish)
            led.run("C03", "recomputed", cells=c03)
            led.run("C04", "recomputed", cells=c04)
            led.run("C05", "recomputed", cells=[dict(cell="NEG-absent_words", called=int(a.n_words_seen.iloc[0]), tested=int(a.n_words.iloc[0]))])
            g0 = G0[G0.policy == pol].set_index("control_id")
            for cid in ("C03", "C04", "C05"):
                rows.append(dict(fish=fish, policy=pol, control_id=cid, result_stored=g0.loc[cid, "result"], result_recomputed=led.rows[cid]["result"],
                                 cells_identical=g0.loc[cid, "cells"] == led.rows[cid]["cells"], n_cells=led.rows[cid]["n_cells"]))
    V = pd.DataFrame(rows)
    os.makedirs(RESULTS, exist_ok=True)
    V.to_csv(os.path.join(RESULTS, f"VERIFY_C03_C04_C05_recomputed_vs_stored_{DATE}.tsv"), **KW)
    print(V.to_string(index=False))


# ------------------------------------------------------------------------------------------------ result state (not found)
def cmd_states():
    """Result state per fish x target at the original policy (all records: minQ 0, duplicates included, MAPQ 0 included),
    control set W25_genome_unique_words_v1.0.2. Junction words are not counted in this lane (no read pass)."""
    from nkmer import result_state as RS
    os.makedirs(RESULTS, exist_ok=True)
    T = fish_table()
    Wt = pd.read_pickle(os.path.join(PANELS, "WORD_ROLES.pkl"))
    fam = Wt[Wt.role == "family_panel"].reset_index(drop=True)
    ctl = Wt[Wt.word_class == "W25_genome_unique_words_v1.0.2"]
    negw = Wt[Wt.role == "NEG"]
    units = {c: (float(g.n_units.iloc[0]), g.unit.iloc[0]) for c, g in fam.groupby("word_class")}
    words = fam[["word_class", "multiplicity", "gc_count"]]
    fi, ci, ni, cgc = fam.union_index.to_numpy(), ctl.union_index.to_numpy(), negw.union_index.to_numpy(), ctl.gc_count.to_numpy()
    del Wt
    P = RS.Params()
    mets, reg = [], []
    for r in T.itertuples():
        gp = os.path.join(FISHOUT, r.fish, "gate_C01_C19.tsv")
        if not r.complete or not os.path.exists(gp):
            continue
        wait_memory(r.fish)
        g = pd.read_csv(gp, sep="\t", dtype=str, keep_default_na=False, usecols=["target", "control_id", "result", "policy"])
        g = g[(g.policy == ORIGINAL) & (g.target == "TAAR|Gar_words")].set_index("control_id").result     # C03-C05, C14: per fish, same for all targets
        checks = {c: g[c] == "PASS" for c in ("C03", "C04", "C05", "C14")}
        c = load_counts(r.folder, 0, ["N_lo", "N_hi", "D_lo", "D_hi"])
        m = RS.target_metrics(r.fish, words, c[fi].astype(float), cgc, c[ci].astype(float), c[ni].astype(float), units, P,
                              sample_checks=checks, policy=ORIGINAL)
        m.insert(1, "store", r.store)
        mets.append(m)
        E = pd.read_csv(os.path.join(r.folder, "estimates.tsv"), sep="\t", low_memory=False, usecols=["target", "control_set", "estimator", "estimate", "policy"])
        E = E[(E.policy == ORIGINAL) & (E.estimator == "ratio_of_sums") & (E.control_set == "W25_genome_unique_words_v1.0.2")].set_index("target").estimate
        reg.append(float(np.nanmax(np.abs(m.set_index("target").dosage_estimate - E.reindex(m.target).to_numpy()))))
        del c
    M = pd.concat(mets, ignore_index=True)
    log(f"metrics: {M['sample'].nunique()} fish, {len(M)} rows; largest |dosage here - stored estimates.tsv| = {max(reg):.3g}")
    D = depth_rows()
    D = D[(D.mapq_policy == "MAPQ0_included") & D.estimator.isin(["U1b_bedcov_gene_sum", "W25_depth_vs_genome"])]
    D = D.rename(columns={"estimate": "depth_estimate"})[["sample", "target", "depth_estimate", "estimator"]].rename(columns={"estimator": "depth_estimator"})
    S = RS.assign_states(M, P, reference_targets=[f"{f}|Gar_words" for f in FAMILIES], depth=D)
    S = S.merge(D[["sample", "target", "depth_estimator"]], on=["sample", "target"], how="left")
    S["rule"] = (f"min_words {P.min_words}; E_one >= {P.min_expected_one_unit:g}; low_cut {P.low_cut:g}; control depth >= {P.min_control_depth:g}; "
                 f"NEG- floor = p{P.neg_percentile:g} of the summed count of n NEG- words ({P.neg_draws} draws, seed {P.seed}); upper bound = one-sided "
                 f"{P.upper_bound_level:g} Poisson; other reference targets (7 Gar-word classes) within {P.other_lo:g}-{P.other_hi:g} x cohort median, >= {P.min_other_ok}; "
                 "junction words not counted (no read pass)")
    S["regression_max_abs_difference_to_stored_estimate"] = max(reg)
    S.to_csv(os.path.join(RESULTS, f"RESULT_STATE_per_fish_x_target_{DATE}.tsv"), **KW)
    S.pivot(index=["store", "sample"], columns="target", values="result_state").reset_index().to_csv(
        os.path.join(RESULTS, f"RESULT_STATE_matrix_fish_x_target_{DATE}.tsv"), **KW)
    S.groupby(["target", "result_state"]).agg(n_fish=("sample", "nunique")).reset_index().pivot(index="target", columns="result_state", values="n_fish").fillna(0).astype(int).reset_index().to_csv(
        os.path.join(RESULTS, f"RESULT_STATE_summary_target_x_state_{DATE}.tsv"), **KW)
    print(S.groupby(["target", "result_state"]).size().unstack(fill_value=0).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["reference", "fish", "tables", "verify", "states"])
    ap.add_argument("--fish", default="")
    a = ap.parse_args()
    {"reference": cmd_reference, "tables": cmd_tables, "verify": cmd_verify, "states": cmd_states}.get(a.cmd, lambda: cmd_fish(a.fish))()


if __name__ == "__main__":
    main()
