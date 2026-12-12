"""Part 2 report of fix round F-C07c: long table, REPORT_cohort_copy_number_v102_<date>.txt, PDF gallery (one page per family).
Reads only the per-fish outputs of fc07c_cohort_gfc.py and earlier result tables (read-only). Words: estimates."""
# ##########################################################################################################################
# MRB063 - METHOD UNDER REVIEW (verify pass of 12 Dec 2026): FAMILY MEMBERSHIP BY DESCRIPTION LABEL. W35_FAM (below) maps
# the panel family ids to W35 description labels, and the families themselves come from fc07c_cohort_gfc.FAMILIES
# (copies selected by LiftOn description text). Not rewritten; no number changed. Outputs: COHORT_LONG_TABLE_v102_2026-12-01,
# COHORT_TABLE_v102_2026-12-01, REPORT_ / GALLERY_cohort_copy_number_v102_2026-12-01 (W35 comparison rows).
# ##########################################################################################################################
from __future__ import annotations

import warnings as _warnings
_MRB063 = ("family membership by description label: MRB063, method under review (fc07c_cohort_report.py: W35_FAM description "
           "map; families from fc07c_cohort_gfc.FAMILIES)")
_warnings.warn(_MRB063, UserWarning, stacklevel=1)
print("WARNING " + _MRB063, file=__import__("sys").stderr)

import json
import os

import numpy as np
import pandas as pd

import fc07c_cohort_gfc as C

W35 = r"F:\data\manuscript_ready\_worklines_2026-11-26\W35_population_markers_encodings\RESULTS\W35_dosage_per_fish_2026-11-27.tsv"
W35_FAM = {"CaSR_like": "CaSR-like", "C_type_lectin": "C-type lectin", "hatching_enzyme_2_like": "hatching enzyme 2-like",
           "aerolysin_like": "aerolysin-like", "TRIM16_like_LG02_LG08": "TRIM-family cluster"}
ORIG = C.policies()[0][4]
COL = {"W25_genome_unique_words_v1.0.2": "#1f5fbf", "W25_controls_inside_BUSCO_miniprot_genes_v1.0.2": "#c8641e"}
SHORT = {"W25_genome_unique_words_v1.0.2": "genome-wide unique words", "W25_controls_inside_BUSCO_miniprot_genes_v1.0.2": "BUSCO-gene subset"}


def q(v, p):
    return float(np.percentile(v, p)) if len(v) else np.nan


def load_all():
    out = []
    for d in sorted(os.listdir(C.FISHD)):
        p = os.path.join(C.FISHD, d, "estimates.tsv")
        if "_head" in d or not os.path.exists(p):
            continue
        out.append(pd.read_csv(p, sep="\t", low_memory=False))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def earlier():
    if not os.path.exists(W35):
        return pd.DataFrame()
    t = pd.read_csv(W35, sep="\t", comment="#")
    return t


def cmd_report():
    E = load_all()
    if E.empty:
        print("no fish estimated yet")
        return
    kw = dict(sep="\t", index=False, lineterminator="\n")
    E.to_csv(os.path.join(C.OUTD, f"COHORT_LONG_TABLE_v102_{C.DATE}.tsv"), **kw)
    keep = ["sample", "family", "target", "policy", "min_base_quality", "duplicates", "mapq", "control_set", "estimator", "estimate",
            "estimate_zeros_kept", "estimate_zeros_excluded", "boot_lo", "boot_hi", "n_units_reference", "unit", "n_words",
            "n_words_missing", "share_target_weight_in_unsupported_gc_classes", "qc_flags", "NEG_absent_share_seen", "call_gate",
            "record_status", "gate_failures", "assembly_version", "read_source", "platform"] + [c for c in E.columns if c.startswith("gate_C")]
    S = E[keep]
    S.to_csv(os.path.join(C.OUTD, f"COHORT_TABLE_v102_{C.DATE}.tsv"), **kw)          # all policies (large: D:)
    S[S.policy == ORIG].to_csv(os.path.join(C.RESULTS, f"COHORT_TABLE_original_policy_v102_{C.DATE}.tsv"), **kw)
    fish = sorted(E["sample"].unique())
    W3 = earlier()
    lines = [f"REPORT cohort copy number of gene-cluster families, fClaHyb v1.0.2 panels, full decode ({C.DATE})",
             "Lane L09 (nkmer, fix round F-C07c Part 2). ESTIMATES from k-mer counts, never validated copy numbers.",
             f"Fish estimated: {len(fish)} ({', '.join(fish)}). Reads: C. gariepinus broodstock CRAMs (Gar v1.0 frame), Illumina, full decode",
             "(samtools view -F 0x900: every primary record incl. unmapped). Panels: words of the LiftOn gene bodies (upper-case segments) screened",
             "on v1.0.2 by discover() (background own); Gar words = ACCEPT, in Gar copies, no Gar off-target; multiplicity = occurrences in the",
             "Gar copies; estimate = n assembled Gar copies x sum(counts) / sum(multiplicity x control depth of the GC class) (ratio of sums).",
             "Control sets (both in every row): W25 genome-unique words re-screened on v1.0.2 (Gar count 1) and its subset inside BUSCO",
             "miniprot genes; the BUSCO CDS control set of decision 26 was NOT built (memory; see receipt). GC model: class trimmed mean",
             "(top 0.5 %, >= 200 controls per class, zeros kept; zeros-excluded column beside). NEG- absent words counted in every pass.",
             "", "GATE: every row's control gate is in the long table (columns gate_C01..gate_C19, call_gate). With the allow-list empty",
             "(default), NOT_TESTED controls fail the gate: NO ROW IS AN ESTIMATE OF RECORD (record_status NOT_OF_RECORD_GATE_FAILED) until",
             "the author allow-lists the controls that cannot be run here (C11-C19 reasons in gate.tsv of each fish).", ""]
    g0 = E[(E.policy == ORIG)].drop_duplicates(["sample"])
    lines.append("Gate failures (original policy, first fish): " + str(g0.gate_failures.iloc[0])[:900])
    lines.append("")
    o = E[(E.policy == ORIG) & (E.estimator == "ratio_of_sums")]
    lines.append("PER FAMILY (policy minQ 0, duplicates included, MAPQ all = the historical W25 policy; ratio of sums; dispersion over fish)")
    hdr = f"{'family / word class':48s} {'control set':26s} {'n':>3s} {'median':>8s} {'IQR':>17s} {'min-max':>17s} {'zeros excl. median':>18s} {'assembled Gar/Mac':>17s}"
    lines.append(hdr)
    fams = pd.read_csv(os.path.join(C.RESULTS, f"FAMILY_LIST_cohort_v102_{C.DATE}.tsv"), sep="\t").set_index("family_id")
    for tgt in sorted(o.target.unique()):
        for cs in COL:
            v = o[(o.target == tgt) & (o.control_set == cs)]
            e, z = v.estimate.dropna().to_numpy(), v.estimate_zeros_excluded.dropna().to_numpy()
            fid = tgt.split("|")[0]
            ng = fams.loc[fid, "n_copies_Gar"] if fid in fams.index else np.nan
            nm = fams.loc[fid, "n_copies_Mac"] if fid in fams.index else np.nan
            lines.append(f"{tgt:48s} {SHORT[cs]:26s} {len(e):3d} {np.median(e) if len(e) else np.nan:8.1f} "
                         f"{q(e, 25):8.1f}-{q(e, 75):8.1f} {np.min(e) if len(e) else np.nan:8.1f}-{np.max(e) if len(e) else np.nan:8.1f} "
                         f"{np.median(z) if len(z) else np.nan:18.1f} {ng:>8} / {nm:<8}")
    lines += ["", "Gar-like vs Mac-like reference: the Gar-word estimate is compared with the assembled Gar and Mac copy numbers; the Mac-only",
              "words (in Mac copies, absent from the Gar haplotype) measure sequence the Gar assembly lacks (expected near 0 in Gar fish).", ""]
    for fid in fams.index:
        if fid == "miR430" or fams.loc[fid, "included"] != "yes":
            continue
        g = o[(o.target == f"{fid}|Gar_words") & (o.control_set == list(COL)[0])].estimate.dropna()
        m = o[(o.target == f"{fid}|Mac_only_words") & (o.control_set == list(COL)[0])].estimate.dropna()
        ng, nm = fams.loc[fid, "n_copies_Gar"], fams.loc[fid, "n_copies_Mac"]
        if len(g):
            med = float(np.median(g))
            near = "Gar-like" if abs(med - ng) <= abs(med - nm) else "Mac-like"
            lines.append(f"  {fid}: Gar-word estimate median {med:.1f} (assembled Gar {ng:g}, Mac {nm:g}) -> nearer the {near} count; "
                         f"Mac-only-word estimate median {np.median(m) if len(m) else np.nan:.2f} Mac-copy equivalents")
    # MAPQ, duplicates, quality and control-set agreement
    lines += ["", "POLICY EFFECTS (median over fish of estimate / estimate under the original policy, genome-wide set, ratio of sums)"]
    base = o[o.control_set == list(COL)[0]].set_index(["sample", "target"]).estimate
    for pol in [p[4] for p in C.policies()][1:]:
        v = E[(E.policy == pol) & (E.estimator == "ratio_of_sums") & (E.control_set == list(COL)[0])].set_index(["sample", "target"]).estimate
        r = (v / base.reindex(v.index)).groupby(level="target").median()
        lines.append(f"  {pol:55s} " + "; ".join(f"{t.split('|')[0]}{'' if t.endswith('Gar_words') else '|' + t.split('|')[1]} {x:.3f}" for t, x in r.items() if np.isfinite(x)))
    lines += ["", "CONTROL SETS SIDE BY SIDE (median over fish of BUSCO-subset / genome-wide estimate, original policy)"]
    w = o.pivot_table(index=["sample", "target"], columns="control_set", values="estimate")
    if all(c in w for c in COL):
        rr = (w[list(COL)[1]] / w[list(COL)[0]]).groupby(level="target").agg(["median", "min", "max"])
        for t, r in rr.iterrows():
            lines.append(f"  {t:48s} median {r['median']:.3f} (range {r['min']:.3f}-{r['max']:.3f})")
    # NEG-
    neg = E[E.policy == ORIG].drop_duplicates("sample")[["sample", "NEG_absent_share_seen", "NEG_absent_n_words"]]
    lines += ["", f"NEG- ABSENT WORDS (original policy): share of {int(neg.NEG_absent_n_words.max())} absent words seen per fish: median "
              f"{neg.NEG_absent_share_seen.median():.4f}, max {neg.NEG_absent_share_seen.max():.4f} (rule <= 0.05 per fish); "
              f"fish over the rule: {', '.join(neg[neg.NEG_absent_share_seen > 0.05]['sample']) or 'none'}"]
    # regression
    lines += ["", "REGRESSION (W25 words in the same pass)"]
    for f in fish:
        try:
            r = json.load(open(os.path.join(C.FISHD, f, "REGRESSION.json")))
        except OSError:
            continue
        lines.append("  " + f + ": " + ", ".join(f"{k}={v}" for k, v in r.items() if k.endswith(("PASS", "different", "equal_pilot", "hairpins_junction")))[:400])
    # earlier analyses
    lines += ["", f"EARLIER ANALYSES OF THE SAME FAMILIES (source {W35}; W35 K6 depth, gene-sum, haploid-equivalent copies)"]
    if len(W3):
        for fid, lab in W35_FAM.items():
            for mq in ("q0", "q20"):
                t = W3[(W3.family == lab) & (W3.mapq == mq)]
                v = pd.to_numeric(t.dosage_gene_sum, errors="coerce").dropna()
                mine = o[(o.target == f"{fid}|Gar_words") & (o.control_set == list(COL)[0])].set_index("sample").estimate
                both = pd.concat([mine, t.set_index("sample").dosage_gene_sum.astype(float)], axis=1, join="inner").dropna()
                rho = both.corr(method="spearman").iloc[0, 1] if len(both) > 3 else np.nan
                lines.append(f"  {fid:28s} W35 K6 {mq}: median {np.median(v) if len(v) else np.nan:.1f} over {len(v)} fish; this run median "
                             f"{np.median(mine) if len(mine) else np.nan:.1f}; Spearman over {len(both)} shared fish {rho:.2f}")
    lines += ["  miR-430: historical W25 30-fish table " + C.HIST_KMER + " (regression above); U1b aerolysin estimate of record:",
              "  F:\\data\\manuscript_ready\\_figure_upgrades_2026-11-26\\U1b_SD_panelE_WGS\\RESULTS\\WGS_aerolysin_Gar_array_30fish_2026-11-27.tsv (depth; other unit)."]
    lines += ["", "FILES", f"  long table (all columns): {os.path.join(C.OUTD, f'COHORT_LONG_TABLE_v102_{C.DATE}.tsv')}",
              f"  table (main columns, all policies): {os.path.join(C.OUTD, f'COHORT_TABLE_v102_{C.DATE}.tsv')}; original policy only: {os.path.join(C.RESULTS, f'COHORT_TABLE_original_policy_v102_{C.DATE}.tsv')}",
              f"  gallery: {os.path.join(C.RESULTS, f'GALLERY_cohort_copy_number_v102_{C.DATE}.pdf')}",
              f"  per fish: {C.FISHD}\\<FISH>\\ (estimates, gate, neg_rows, gc_support, control_sets_side_by_side, REGRESSION.json)"]
    p = os.path.join(C.RESULTS, f"REPORT_cohort_copy_number_v102_{C.DATE}.txt")
    open(p, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    gallery(E, fams)


def gallery(E, fams):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    p = os.path.join(C.RESULTS, f"GALLERY_cohort_copy_number_v102_{C.DATE}.pdf")
    o = E[E.estimator == "ratio_of_sums"]
    rng = np.random.default_rng(1)
    with PdfPages(p) as pdf:
        for tgt in sorted(o.target.unique()):
            v = o[o.target == tgt]
            rows = []
            for pol in [x[4] for x in C.policies()]:
                for cs in COL:
                    rows.append((pol, cs, v[(v.policy == pol) & (v.control_set == cs)].estimate.dropna().to_numpy()))
            fig, ax = plt.subplots(figsize=(10, 8.5))
            for i, (pol, cs, e) in enumerate(rows):
                y = len(rows) - i
                if len(e) >= 3:
                    vp = ax.violinplot([e], positions=[y], vert=False, widths=0.8, showextrema=False)
                    for b in vp["bodies"]:
                        b.set_facecolor(COL[cs])
                        b.set_alpha(0.25)
                ax.scatter(e, y + rng.uniform(-0.15, 0.15, len(e)), s=22, color=COL[cs], edgecolor="white", linewidth=0.5, zorder=3)
                if len(e):
                    ax.plot([np.median(e)] * 2, [y - 0.35, y + 0.35], color="black", lw=1.5)
            ax.set_yticks([len(rows) - i for i in range(len(rows))])
            ax.set_yticklabels([f"{pol.replace('|', ', ')}\n{SHORT[cs]}" for pol, cs, _ in rows], fontsize=7.5)
            for ti, cs in zip(ax.get_yticklabels(), [r[1] for r in rows]):
                ti.set_color(COL[cs])
            fid = tgt.split("|")[0]
            ref = []
            if fid in fams.index and np.isfinite(fams.loc[fid, "n_copies_Gar"]):
                nu = float(v.n_units_reference.iloc[0])
                ax.axvline(nu, color="grey", ls="--", lw=1)
                ax.text(nu, len(rows) + 0.6, f" assembled ({nu:g} {v.unit.iloc[0]}s)", fontsize=9, color="grey", va="bottom")
                ref.append(nu)
            ax.set_ylim(0.3, len(rows) + 1.2)
            ax.set_xlabel(f"estimate ({v.unit.iloc[0]} equivalents per haploid genome; ratio of sums)", fontsize=11)
            ax.set_title(f"{tgt}: {v['sample'].nunique()} fish, every read policy x both control sets (gate: {v.call_gate.iloc[0]})", fontsize=12)
            neg = E[(E.policy == ORIG)].drop_duplicates("sample").NEG_absent_share_seen.to_numpy()
            fig.text(0.01, 0.01, f"NEG- absent words, share seen per fish (original policy): median {np.median(neg):.4f}, max {np.max(neg):.4f} "
                     f"(rule <= 0.05). Black tick = median over fish. Dots = fish. Not estimates of record (gate).", fontsize=8.5)
            fig.tight_layout(rect=(0, 0.03, 1, 1))
            pdf.savefig(fig, dpi=450)
            plt.close(fig)
        # NEG- page: absent-word share per fish and policy
        fig, ax = plt.subplots(figsize=(10, 6))
        nn = E.drop_duplicates(["sample", "policy"])
        pols = [x[4] for x in C.policies()]
        for i, pol in enumerate(pols):
            e = nn[nn.policy == pol].NEG_absent_share_seen.to_numpy()
            ax.scatter(e, np.full(e.size, len(pols) - i) + rng.uniform(-0.15, 0.15, e.size), s=20, color="#555555")
        ax.axvline(0.05, color="#b00020", ls="--", lw=1)
        ax.text(0.05, len(pols) + 0.5, " rule: <= 0.05 per fish", color="#b00020", fontsize=9)
        ax.set_yticks(range(len(pols), 0, -1))
        ax.set_yticklabels([f"NEG- absent words | {p_.replace('|', ', ')}" for p_ in pols], fontsize=8)
        ax.set_xlabel("share of the NEG- absent words seen in the reads", fontsize=11)
        ax.set_title("NEG- control: words absent from v1.0.2, every pass", fontsize=12)
        fig.tight_layout()
        pdf.savefig(fig, dpi=450)
        plt.close(fig)
    print("gallery", p)
