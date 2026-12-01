"""Cohort copy-number ESTIMATES (F-C07c run, v1.0.2 panels) coloured by pedigree network component (canonical CC1-CC6) and by the
arrangement genotype of overlapping candidate polyINVs; exploratory Kruskal-Wallis permutation tests. Read-only on every input.
The gallery function is copied from fc07c_cohort_report.gallery (original not edited); only the dot colours and the key changed.
Run: python fc07d_cohort_by_cc_inversion.py   (no arguments; inputs below)."""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

DATE = "2026-12-01"
LANE = r"F:\data\_WL_GFC_SD_closure_2026-11-29\L09_nucleotide_kmer_engine"
RESULTS = os.path.join(LANE, "RESULTS")
LONG = r"D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\cohort_run_v102_2026-12-01\COHORT_LONG_TABLE_v102_2026-12-01.tsv"
FAMLIST = os.path.join(RESULTS, f"FAMILY_LIST_cohort_v102_{DATE}.tsv")
PNGD = r"D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\by_CC_inversion_2026-12-01"
GF = r"F:\data\Gariepinus_families_v1.0"
INV41 = GF + r"\_inversions_localPCA_sv_discovery\tables\inv41.bed"
KCALL = GF + r"\_inversions_localPCA_sv_discovery\tables\{}_karyotype_calls.tsv"
KVEC = GF + r"\_inv_vectors_haplotypes\tables\KARYOTYPE_VECTORS.tsv"
EDGES = GF + r"\_shared_parent_links\rerun_canonical188_2026-10-29\postaudit_edges_canonical188_v02.tsv"
FLAYER = GF + r"\_shared_parent_links\rerun_canonical188_2026-10-29\vectors_lp01\canonical188\family_layer.tsv"
MEMB216 = GF + r"\_fs_families\tables\Supplementary_Table_FS_membership_216_v01.tsv"
XWALK = r"F:\data\_WL_W26b_shared_parent_LP01_2026-12-01\RESULTS\CC_crosswalk_W26b_2026-12-01.tsv"
MASK = {"C_gar_LG15": (1806485, 4039272)}   # v1.0.2 masked Gar interval (BED); inv41 is on the Gar frame only

ORIG = "minQ=0|duplicates included|MAPQ all (0 included)"
POLS = [f"minQ={q}|duplicates {d}|MAPQ {'all (0 included)' if m == 'all' else '>= 20 only'}"
        for q in (0, 20) for d in ("included", "excluded") for m in ("all", "ge20")]   # = fc07c_cohort_gfc.policies() order
COL = {"W25_genome_unique_words_v1.0.2": "#1f5fbf", "W25_controls_inside_BUSCO_miniprot_genes_v1.0.2": "#c8641e"}
SHORT = {"W25_genome_unique_words_v1.0.2": "genome-wide unique words", "W25_controls_inside_BUSCO_miniprot_genes_v1.0.2": "BUSCO-gene subset"}
PRIMARY_CS = "W25_genome_unique_words_v1.0.2"
CC_COL = {"CC1": "#0072B2", "CC2": "#E69F00", "CC3": "#009E73", "CC4": "#CC79A7", "CC5": "#D55E00", "CC6": "#56B4E9",
          "not in network": "#9a9a9a"}
GT_COL = {"STD/STD": "#1f5fbf", "STD/INV": "#8e44ad", "INV/INV": "#c0392b", "unresolved": "#9a9a9a"}
B = 9999
B_NEG_SHUF, B_NEG_PERM = 1000, 999


# ---------------------------------------------------------------- inputs
def load_inputs():
    E = pd.read_csv(LONG, sep="\t", low_memory=False,
                    usecols=["sample", "target", "policy", "control_set", "estimator", "estimate", "call_gate", "unit", "n_units_reference",
                             "NEG_absent_share_seen"])
    E = E[E.estimator == "ratio_of_sums"].copy()
    fams = pd.read_csv(FAMLIST, sep="\t").set_index("family_id")
    inv = pd.read_csv(INV41, sep="\t", header=None, names=["chrom", "start", "end"])
    inv["inv_id"] = inv.chrom.str.replace("C_gar_", "") + "_" + inv.start.astype(str) + "_" + inv.end.astype(str)
    return E, fams, inv


def parse_span(s):
    a, b = str(s).split("-")
    return int(a), int(b)


def overlap_table(fams, inv):
    rows = []
    for fid, r in fams.iterrows():
        if r["included"] != "yes":
            continue
        ch = r["Gar_contigs"]
        s, e = parse_span(r["Gar_span"])
        sub = inv[inv.chrom == ch]
        best = None
        for _, iv in sub.iterrows():
            if s >= iv.start and e <= iv.end:
                st, d = "inside", 0
            elif s < iv.end and e > iv.start:
                st, d = "overlapping", 0
            else:
                st, d = "outside", int(min(abs(s - iv.end), abs(iv.start - e)))
            key = (0 if st != "outside" else 1, d)
            if best is None or key < best[0]:
                best = (key, st, iv.inv_id, d, int(iv.start), int(iv.end))
        m = MASK.get(ch)
        masked = "yes" if m and s < m[1] and e > m[0] else "no"
        if best is None:
            rows.append(dict(family=fid, Gar_locus=f"{ch}:{s}-{e}", Mac_locus=f"{r['Mac_contigs']}:{r['Mac_span']}" if isinstance(r["Mac_contigs"], str) else "",
                             status="outside", inv_id="none on this LG", inv_interval="", distance_bp="", locus_in_v102_mask=masked))
        else:
            _, st, iid, d, a, b = best
            rows.append(dict(family=fid, Gar_locus=f"{ch}:{s}-{e}", Mac_locus=f"{r['Mac_contigs']}:{r['Mac_span']}" if isinstance(r["Mac_contigs"], str) else "",
                             status=st, inv_id=iid if st != "outside" else f"nearest {iid}", inv_interval=f"{ch}:{a}-{b}", distance_bp=d,
                             locus_in_v102_mask=masked))
    return pd.DataFrame(rows)


def fish_table(fish, ov):
    xw = pd.read_csv(XWALK, sep="\t")
    fam2cc = {f: r["canonical_CC (Fig. 6C label)"] for _, r in xw.iterrows() for f in r["families"].split(",")}
    # check the crosswalk against the record edges (component column)
    ed = pd.read_csv(EDGES, sep="\t")
    rec = {}
    for _, r in ed.iterrows():
        for f in (r.A, r.B):
            rec.setdefault(f, set()).add(int(r.component))
    for f, cc in fam2cc.items():
        assert rec.get(f) == {int(cc[2:])}, (f, cc, rec.get(f))
    fl = pd.read_csv(FLAYER, sep="\t").set_index("fish_id")
    mb = pd.read_csv(MEMB216, sep="\t").set_index("sample_id")
    kv = pd.read_csv(KVEC, sep="\t", index_col=0)
    gmap = {0: "STD/STD", 1: "STD/INV", 2: "INV/INV"}
    invs = sorted(set(ov[ov.status != "outside"].inv_id))
    rows = []
    for f in fish:
        if f in fl.index:
            fam, src = fl.loc[f, "family"], "canonical188 family_layer"
        elif f in mb.index:
            lab = str(mb.loc[f, "family_label"])
            fam = ("F" + str(int(lab[1:]))) if lab.startswith("F") else lab
            src = "membership_216 (not in the 188 layer)"
        else:
            fam, src = "not in the 216 membership", ""
        cc = fam2cc.get(fam, "not in network")
        row = dict(sample=f, broodstock_family=fam, family_source=src, network_component=cc)
        for iid in invs:
            kc = pd.read_csv(KCALL.format(iid), sep="\t").set_index("sample")
            g1 = gmap.get(int(kc.loc[f, "geno_code"])) if f in kc.index else "unresolved"
            col = iid.split("_")[0] + ":" + iid.split("_")[1] + "-" + iid.split("_")[2]
            g2 = gmap.get(int(kv.loc[f, col])) if (f in kv.index and col in kv.columns) else "unresolved"
            row[f"{iid}_genotype"] = g1 if g1 == g2 else f"unresolved (calls {g1} vs vectors {g2})"
        rows.append(row)
    return pd.DataFrame(rows), invs


# ---------------------------------------------------------------- statistics
def kw_H(ranks, onehot):
    """Kruskal-Wallis H (tie correction applied by the caller-constant factor) for rank matrix (P x n) and group one-hot (n x k)."""
    n = ranks.shape[-1]
    ni = onehot.sum(0)
    R = ranks @ onehot
    return 12.0 / (n * (n + 1)) * (R ** 2 / ni).sum(-1) - 3 * (n + 1)


def onehot(labels):
    u = sorted(set(labels))
    return np.array([[1.0 if l == g else 0.0 for g in u] for l in labels]), u


def perm_kw(x, labels, b=B, rng=None, strata=None):
    from scipy.stats import rankdata
    x = np.asarray(x, float)
    labels = np.asarray(labels)
    if len(set(labels)) < 2:
        return np.nan, np.nan
    r = rankdata(x)
    oh, _ = onehot(list(labels))
    h0 = kw_H(r[None, :], oh)[0]
    rng = rng or np.random.default_rng(7)
    if strata is None:
        P = np.argsort(rng.random((b, len(x))), axis=1)
        hp = kw_H(r[P], oh)
    else:
        strata = np.asarray(strata)
        idx = np.tile(np.arange(len(x)), (b, 1))
        for s in set(strata):
            w = np.where(strata == s)[0]
            if len(w) > 1:
                idx[:, w] = w[np.argsort(rng.random((b, len(w))), axis=1)]
        hp = kw_H(r[idx], oh)   # labels permuted within strata == ranks permuted within strata
    p = (1 + np.sum(hp >= h0 - 1e-9)) / (b + 1)
    return float(h0), float(p)


def bh(p):
    p = np.asarray(p, float)
    m = np.sum(np.isfinite(p))
    o = np.argsort(np.where(np.isfinite(p), p, np.inf))
    q = np.full(p.shape, np.nan)
    prev = 1.0
    for rank in range(m, 0, -1):
        i = o[rank - 1]
        prev = min(prev, p[i] * m / rank)
        q[i] = prev
    return q


def grp_summary(x, labels):
    d = {}
    for g in sorted(set(labels)):
        v = np.asarray(x)[np.asarray(labels) == g]
        d[g] = f"{g} n={len(v)} median {np.median(v):.1f} (IQR {np.percentile(v, 25):.1f}-{np.percentile(v, 75):.1f})"
    return "; ".join(d.values())


# ---------------------------------------------------------------- gallery (copied from fc07c_cohort_report.gallery; colours changed)
def gallery(E, fams, FT, ov, pdf_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.lines import Line2D
    os.makedirs(PNGD, exist_ok=True)
    o = E
    pages = []
    for tgt in sorted(o.target.unique()):
        fid = tgt.split("|")[0]
        pages.append((tgt, "network_component", CC_COL, "pedigree network component (canonical CC, 188-fish layer)"))
        hit = ov[(ov.family == fid) & (ov.status != "outside")]
        for iid in hit.inv_id:
            pages.append((tgt, f"{iid}_genotype", GT_COL, f"arrangement genotype, candidate polyINV {iid}"))
    ft = FT.set_index("sample")
    pngs = []
    with PdfPages(pdf_path) as pdf:
        for pi, (tgt, colkey, cmap, keytitle) in enumerate(pages):
            rng = np.random.default_rng(1)
            v = o[o.target == tgt]
            rows = []
            for pol in POLS:
                for cs in COL:
                    w = v[(v.policy == pol) & (v.control_set == cs)].dropna(subset=["estimate"])
                    rows.append((pol, cs, w.estimate.to_numpy(), w["sample"].to_numpy()))
            fig, ax = plt.subplots(figsize=(10, 10))
            for i, (pol, cs, e, smp) in enumerate(rows):
                y = len(rows) - i
                if len(e) >= 3:
                    vp = ax.violinplot([e], positions=[y], vert=False, widths=0.8, showextrema=False)
                    for b_ in vp["bodies"]:
                        b_.set_facecolor(COL[cs])
                        b_.set_alpha(0.25)
                cols = [cmap.get(str(ft.loc[s, colkey]), "#9a9a9a") for s in smp]
                ax.scatter(e, y + rng.uniform(-0.15, 0.15, len(e)), s=24, color=cols, edgecolor="white", linewidth=0.5, zorder=3)
                if len(e):
                    ax.plot([np.median(e)] * 2, [y - 0.35, y + 0.35], color="black", lw=1.5)
            ax.set_yticks([len(rows) - i for i in range(len(rows))])
            ax.set_yticklabels([f"{pol.replace('|', ', ')}\n{SHORT[cs]}" for pol, cs, _, _ in rows], fontsize=7.5)
            for ti, cs in zip(ax.get_yticklabels(), [r[1] for r in rows]):
                ti.set_color(COL[cs])
            if fid := tgt.split("|")[0]:
                if fid in fams.index and np.isfinite(fams.loc[fid, "n_copies_Gar"]):
                    nu = float(v.n_units_reference.iloc[0])
                    ax.axvline(nu, color="grey", ls="--", lw=1)
                    ax.text(nu, len(rows) + 0.6, f" assembled ({nu:g} {v.unit.iloc[0]}s)", fontsize=9, color="grey", va="bottom")
            ax.set_ylim(0.3, len(rows) + 1.2)
            ax.set_xlabel(f"estimate ({v.unit.iloc[0]} equivalents per haploid genome; ratio of sums)", fontsize=11)
            ax.set_title(f"{tgt}: {v['sample'].nunique()} fish, every read policy x both control sets (gate: {v.call_gate.iloc[0]})\n"
                         f"dots coloured by {keytitle}", fontsize=11)
            counts = ft[colkey].astype(str).value_counts()
            handles = [Line2D([0], [0], marker="o", ls="", markerfacecolor=c, markeredgecolor="white", markersize=8,
                              label=f"{k} ({counts.get(k, 0)} fish)") for k, c in cmap.items() if counts.get(k, 0) > 0]
            other = [k for k in counts.index if k not in cmap]
            if other:
                handles.append(Line2D([0], [0], marker="o", ls="", markerfacecolor="#9a9a9a", markeredgecolor="white", markersize=8,
                                      label=f"other / unresolved ({int(counts[other].sum())} fish)"))
            handles.append(Line2D([0], [0], color="black", lw=1.5, label="median over fish"))
            handles += [Line2D([0], [0], color=c, lw=8, alpha=0.25, label=f"violin: {SHORT[k]} control set") for k, c in COL.items()]
            ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3, fontsize=9, frameon=False,
                      title="dot colour = " + ("network component" if colkey == "network_component" else "arrangement genotype"), title_fontsize=9)
            neg = E[(E.policy == ORIG)].drop_duplicates("sample").NEG_absent_share_seen.to_numpy()
            fig.text(0.01, 0.005, f"NEG- absent words, share seen per fish (original policy): median {np.median(neg):.4f}, max {np.max(neg):.4f} "
                     f"(rule <= 0.05).\nBlack tick = median over fish. Dots = fish. Not estimates of record (gate).", fontsize=8.5)
            fig.tight_layout(rect=(0, 0.04, 1, 1))
            pdf.savefig(fig, dpi=450)
            png = os.path.join(PNGD, f"p{pi + 1:02d}_{tgt.replace('|', '__')}_by_{colkey}.png")
            fig.savefig(png, dpi=450)
            pngs.append(png)
            plt.close(fig)
    return pngs


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    E, fams, inv = load_inputs()
    ov = overlap_table(fams, inv)
    fish = sorted(E["sample"].unique())
    FT, invs = fish_table(fish, ov)
    kw = dict(sep="\t", index=False, lineterminator="\n")
    ov.to_csv(os.path.join(RESULTS, f"OVERLAP_families_candidate_polyINVs_{DATE}.tsv"), **kw)

    prim = E[(E.policy == ORIG) & (E.control_set == PRIMARY_CS)].pivot_table(index="sample", columns="target", values="estimate")
    prim = prim.reindex(fish)
    ft = FT.set_index("sample")
    rng = np.random.default_rng(20261201)
    tests = []
    innet = ft.network_component != "not in network"
    targets = list(prim.columns)
    # family-level unit for CC (fish of one broodstock family are not independent): one fish per family (lowest id) and family median
    first = ft.reset_index().sort_values("sample").drop_duplicates("broodstock_family").set_index("sample")
    for tgt in targets:
        x = prim[tgt]
        fid = tgt.split("|")[0]
        m = innet & x.notna()
        h, p = perm_kw(x[m], ft.network_component[m], rng=rng)
        tests.append(dict(test="CC (in-network fish)", target=tgt, n_fish=int(m.sum()), n_groups=ft.network_component[m].nunique(), H=h, P_perm=p,
                          in_BH="yes", groups=grp_summary(x[m], ft.network_component[m])))
        m2 = x.notna()
        if (~innet).any():   # only a different test when some fish are outside the 110-fish network (decided before the run)
            h, p = perm_kw(x[m2], ft.network_component[m2], rng=rng)
            tests.append(dict(test="CC + 'not in network' as a group (all fish)", target=tgt, n_fish=int(m2.sum()),
                              n_groups=ft.network_component[m2].nunique(), H=h, P_perm=p, in_BH="yes", groups=grp_summary(x[m2], ft.network_component[m2])))
        f1 = first.index[first.network_component != "not in network"]
        h, p = perm_kw(x[f1], ft.network_component[f1], rng=rng)
        tests.append(dict(test="CC, one fish per broodstock family (lowest id), in-network", target=tgt, n_fish=len(f1),
                          n_groups=ft.network_component[f1].nunique(), H=h, P_perm=p, in_BH="no (sensitivity)", groups=grp_summary(x[f1], ft.network_component[f1])))
        d = pd.DataFrame({"x": x, "fam": ft.broodstock_family, "cc": ft.network_component})[innet]
        fm = d.groupby("fam").agg(x=("x", "median"), cc=("cc", "first"))
        h, p = perm_kw(fm.x, fm.cc, rng=rng)
        tests.append(dict(test="CC, broodstock-family medians, in-network", target=tgt, n_fish=f"{len(fm)} families", n_groups=fm.cc.nunique(),
                          H=h, P_perm=p, in_BH="no (sensitivity)", groups=grp_summary(fm.x, fm.cc)))
        for iid in ov[(ov.family == fid) & (ov.status != "outside")].inv_id:
            g = ft[f"{iid}_genotype"]
            ok = g.isin(["STD/STD", "STD/INV", "INV/INV"]) & x.notna()
            h, p = perm_kw(x[ok], g[ok], rng=rng)
            tests.append(dict(test=f"genotype {iid} (all fish)", target=tgt, n_fish=int(ok.sum()), n_groups=g[ok].nunique(), H=h, P_perm=p,
                              in_BH="yes", groups=grp_summary(x[ok], g[ok])))
            h, p = perm_kw(x[ok], g[ok], rng=rng, strata=ft.broodstock_family[ok].to_numpy())
            fam_mixed = sum(1 for _, s in g[ok].groupby(ft.broodstock_family[ok]) if s.nunique() > 1)
            n_inf = int(sum(len(s) for _, s in g[ok].groupby(ft.broodstock_family[ok]) if s.nunique() > 1))
            tests.append(dict(test=f"genotype {iid}, labels permuted WITHIN broodstock family", target=tgt,
                              n_fish=f"{int(ok.sum())} ({n_inf} fish in {fam_mixed} families with >1 genotype carry the permutation)",
                              n_groups=g[ok].nunique(), H=h, P_perm=p, in_BH="no (sensitivity)", groups=""))
    T = pd.DataFrame(tests)
    inb = T.in_BH == "yes"
    T["BH_q"] = np.nan
    T.loc[inb, "BH_q"] = bh(T.loc[inb, "P_perm"].to_numpy())
    n_bh = int(inb.sum())

    # POS- control: TRIM16 Gar-word estimates re-assigned in sorted order to the in-network CC labels (known-answer separation)
    tg = "TRIM16_like_LG02_LG08|Gar_words"
    m = innet & prim[tg].notna()
    lab = np.sort(ft.network_component[m].to_numpy())
    h, p_pos = perm_kw(np.sort(prim[tg][m].to_numpy()), lab, rng=rng)
    pos = f"POS- sorted assignment (TRIM16 Gar-word estimates sorted onto sorted CC labels, n={int(m.sum())}): H {h:.2f}, permutation P {p_pos:.4g}"

    # NEG- control: shuffled CC labels, per cell (target) rate of P < 0.05 over 1,000 shuffles (999 permutations each)
    tneg = time.time()
    neg_rows = []
    for tgt in targets:
        x = prim[tgt][innet].to_numpy()
        labs = ft.network_component[innet].to_numpy()
        hits = 0
        for k in range(B_NEG_SHUF):
            _, p = perm_kw(x, rng.permutation(labs), b=B_NEG_PERM, rng=rng)
            hits += p < 0.05
        neg_rows.append(dict(cell=f"NEG- shuffled CC labels | {tgt}", shuffles=B_NEG_SHUF, permutations_each=B_NEG_PERM, rate_P_lt_0_05=hits / B_NEG_SHUF,
                             verdict="PASS" if hits / B_NEG_SHUF <= 0.05 else "FAIL"))
    NEG = pd.DataFrame(neg_rows)
    tneg = time.time() - tneg

    # TRIM16 bimodality: split at the largest gap of the primary column; stability over all 16 policy x control-set columns
    xs = prim[tg].sort_values()
    gaps = np.diff(xs.to_numpy())
    gi = int(np.argmax(gaps))
    cut = (xs.iloc[gi] + xs.iloc[gi + 1]) / 2
    grp = pd.Series(np.where(prim[tg] > cut, "upper", "lower"), index=prim.index)
    allcols = E[E.target == tg].pivot_table(index="sample", columns=["policy", "control_set"], values="estimate").reindex(fish)
    stab = []
    for c in allcols.columns:
        v = allcols[c].sort_values()
        j = int(np.argmax(np.diff(v.to_numpy())))
        cc_ = (v.iloc[j] + v.iloc[j + 1]) / 2
        g2 = pd.Series(np.where(allcols[c] > cc_, "upper", "lower"), index=allcols.index)
        stab.append((c, float(v.iloc[j]), float(v.iloc[j + 1]), int((g2 != grp).sum())))
    BT = FT.copy()
    BT["TRIM16_Gar_estimate_primary"] = prim[tg].reindex(BT["sample"]).round(2).to_numpy()
    BT["TRIM16_group"] = grp.reindex(BT["sample"]).to_numpy()
    for t_ in targets:
        BT[f"est_{t_}"] = prim[t_].reindex(BT["sample"]).round(3).to_numpy()
    BT.to_csv(os.path.join(RESULTS, f"PERFISH_cohort_CC_genotype_estimates_{DATE}.tsv"), **kw)
    T.to_csv(os.path.join(RESULTS, f"TESTS_cohort_copy_number_by_CC_inversion_{DATE}.tsv"), **kw)
    NEG.to_csv(os.path.join(RESULTS, f"NEG_shuffled_CC_{DATE}.tsv"), **kw)
    # contingency TRIM16 group x CC; x network
    ct_cc = pd.crosstab(BT.network_component, BT.TRIM16_group)
    ct_fam = pd.crosstab(BT.broodstock_family, BT.TRIM16_group)
    # Fisher-like permutation for group x CC association (in-network fish): chi-square statistic permutation
    def chi(tab):
        tab = np.asarray(tab, float)
        ex = tab.sum(1, keepdims=True) * tab.sum(0, keepdims=True) / tab.sum()
        return float(((tab - ex) ** 2 / np.where(ex > 0, ex, 1)).sum())
    d = BT[BT.network_component != "not in network"]
    c0 = chi(pd.crosstab(d.network_component, d.TRIM16_group))
    gg = d.TRIM16_group.to_numpy()
    ci = pd.factorize(d.network_component)[0]
    gi_ = (gg == "upper").astype(int)
    k = ci.max() + 1
    cnt = 0
    for _ in range(B):
        pg = rng.permutation(gi_)
        cnt += chi(np.bincount(ci * 2 + pg, minlength=2 * k).reshape(k, 2)) >= c0 - 1e-9
    p_grp_cc = (1 + cnt) / (B + 1)
    # family purity of the TRIM16 groups
    mixed = [f for f, r in ct_fam.iterrows() if (r > 0).sum() > 1]
    # descriptive only (not tested): TRIM16 group x genotype of the nearest candidate polyINV on the same LG (outside the locus)
    near = ov.loc[ov.family == "TRIM16_like_LG02_LG08", "inv_id"].iloc[0].replace("nearest ", "")
    kc = pd.read_csv(KCALL.format(near), sep="\t").set_index("sample")
    BT[f"{near}_genotype_descriptive"] = [{0: "STD/STD", 1: "STD/INV", 2: "INV/INV"}.get(int(kc.loc[s, "geno_code"]), "unresolved")
                                          if s in kc.index else "unresolved" for s in BT["sample"]]
    ct_near = pd.crosstab(BT[f"{near}_genotype_descriptive"], BT.TRIM16_group)
    BT.to_csv(os.path.join(RESULTS, f"PERFISH_cohort_CC_genotype_estimates_{DATE}.tsv"), **kw)

    pdf_path = os.path.join(RESULTS, f"GALLERY_cohort_copy_number_v102_by_CC_and_inversion_{DATE}.pdf")
    pngs = gallery(E, fams, FT, ov, pdf_path)
    return dict(ov=ov, FT=FT, BT=BT, T=T, NEG=NEG, pos=pos, n_bh=n_bh, cut=cut, gap=(xs.iloc[gi], xs.iloc[gi + 1]), stab=stab, ct_cc=ct_cc,
                ct_fam=ct_fam, ct_near=ct_near, near=near, p_grp_cc=p_grp_cc, c0=c0, mixed=mixed, pdf=pdf_path, pngs=pngs, tneg=tneg, t=time.time() - t0, invs=invs, prim=prim)


if __name__ == "__main__":
    import pickle
    R = main()
    pickle.dump(R, open(os.path.join(PNGD, "fc07d_results.pkl"), "wb"))
    print(R["ov"].to_string())
    print(R["T"].to_string())
    print(R["NEG"].to_string())
    print(R["pos"], R["p_grp_cc"], R["c0"], R["cut"], R["gap"], R["mixed"], R["tneg"], R["t"])
    print(R["ct_cc"]); print(R["ct_fam"])
    for s in R["stab"]:
        print(s)
