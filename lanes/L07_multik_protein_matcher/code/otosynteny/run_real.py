"""Run of the real computation (items OTO.I001 - OTO.I015) and its tables. See real.py for inputs."""
import json
import os
import time

import numpy as np
import pandas as pd

from . import core, analysis, real

WIDE_MEASURES = ["n_partner_a", "n_partner_b", "shared", "shared_left", "shared_right", "shared_frac_a", "shared_frac_b", "shared_frac",
                 "order_chain", "order_frac", "block_direction", "side_frac", "nb_rel_same", "nb_rel_opposite", "orient_agree_focal",
                 "orient_agree_direction", "chr_end", "gap_in_window", "excluded_window", "tandem_a", "tandem_b", "class"]


def w(df, out, name):
    path = os.path.join(out, name)
    df.to_csv(path, sep="\t", index=False, na_rep="NA", lineterminator="\n", compression="gzip" if name.endswith(".gz") else None)
    return path


def run(out, paths=None, settings=None, log=print):
    s = settings or core.SETTINGS
    os.makedirs(out, exist_ok=True)
    T = [("start", time.time())]

    def tick(name):
        T.append((name, time.time()))
        log("  [time] %-34s %6.1f s" % (name, T[-1][1] - T[-2][1]))
    D = real.load(paths)
    tick("load tables, GFF, gene order")
    p, P, A, B = D["paths"], D["P"], D["A"], D["B"]
    pairs = list(zip(P.gar_id, P.mac_id))
    log("pairs %d | Gar genes ranked %d | Mac genes ranked %d" % (len(P), len(A), len(B)))
    status = {}

    # ---- I001 reproduce the stored J4
    j4 = real.reproduce_j4(P, p)
    stored = pd.read_csv(p["pairs"], sep="\t", usecols=["jaccard4"], float_precision="round_trip").jaccard4.values   # exact text -> float
    dmax = float(np.abs(j4 - stored).max())
    status["I001"] = dict(n=len(P), max_abs_difference=dmax, n_equal=int((j4 == stored).sum()))
    log("I001 J4 recomputed: %d of %d equal to the stored value, max abs difference %.1e" % (status["I001"]["n_equal"], len(P), dmax))
    tick("J4 recomputation")

    # ---- I005-I009 measures; I010 controls and thresholds
    tab = analysis.pair_table(A, B, pairs, s, D["gaps_a"], D["gaps_b"], D["excl_a"], D["excl_b"], pair_ids=list(P.Orthogroup))
    tick("per-pair measures, 3 windows")
    gs, n_syn, n_blk = real.genespace(p, D["gname"], P)
    pos = {pr for pr, an, nb in zip(pairs, gs.gs_anchor, gs.gs_block_anchors) if an and nb >= s["pos_block_min_anchors"]}
    ctrl = analysis.controls(A, B, pairs, s, pos_pairs=pos)
    tick("controls, 3 windows")
    thr, scan = analysis.calibrate_all(ctrl, s)
    tick("threshold calibration")
    log("thresholds on shared_frac (proposals): %s" % thr)
    tab = analysis.add_classes(tab, thr, s)
    tab = analysis.add_position_classes(tab)
    # ---- position-aware class (Addendum 2): separate columns, separate class, separate files
    ctrl = analysis.add_position_classes(analysis.add_classes(ctrl, thr, s))
    pc_rows = []
    for (W, g), d in ctrl.groupby(["W", "group"], sort=True):
        ns = int((d["class"] == "supported").sum())
        off = d["pos_offset"].abs()
        det = d["class"].eq("supported") & d["pos_offset"].notna()
        pc_rows.append(dict(W=W, group=g, n=len(d), neighbourhood_supported=ns,
                            position_supported=int((d.pos_class == core.POSITION_CLASSES[0]).sum()),
                            position_discordant=int((d.pos_class == core.POSITION_CLASSES[1]).sum()),
                            position_unresolved=int((d.pos_class == core.POSITION_CLASSES[2]).sum()),
                            pct_position_supported_of_n=100.0 * float((d.pos_class == core.POSITION_CLASSES[0]).mean()),
                            position_supported_but_other_partnered_gene_at_rank=int(((d.pos_class == core.POSITION_CLASSES[0]) & (d.pos_other_at_predicted == 1)).sum()),
                            position_supported_and_rank_offset_0=int(((d.pos_class == core.POSITION_CLASSES[0]) & (d.pos_offset == 0)).sum()),
                            position_supported_and_both_immediate_neighbours_agree=int(((d.pos_class == core.POSITION_CLASSES[0]) & (d.imm_agree == 2)).sum()),
                            pct_neighbourhood_supported_of_n=100.0 * ns / len(d),
                            offset_0=int((det & (off == 0)).sum()), offset_1=int((det & (off > 0) & (off <= 1)).sum()),
                            offset_further=int((det & (off > 1)).sum()),
                            position_supported_if_tolerance_1=int((det & (off <= 1)).sum()),
                            other_partnered_gene_at_predicted_rank=int((det & (d.pos_other_at_predicted == 1)).sum())))
    pos_ctrl = pd.DataFrame(pc_rows)
    tick("position classes")

    # ---- I002-I004 joins, wide table with every original pair id
    rbh, gm, mg = real.rbh_pairs(p)
    wide = P[["Orthogroup", "gar_id", "mac_id", "gar_default", "mac_default", "len_gar", "len_mac", "id_global", "id_aligned",
              "jaccard4", "coverage", "single_copy_all17"]].copy()
    wide["jaccard4_recomputed"] = j4
    t3 = tab[tab.W == s["windows"][0]].reset_index(drop=True)
    assert list(t3.pair_id) == list(P.Orthogroup) and list(t3.a_id) == list(P.gar_id)
    for c in ("chrom_a", "start_a", "end_a", "strand_a", "rank_a", "chrom_b", "start_b", "end_b", "strand_b", "rank_b", "focal_rel",
              "noncorresponding_chrom", "excluded_focal"):
        wide[{"chrom_a": "gar_chrom", "start_a": "gar_start", "end_a": "gar_end", "strand_a": "gar_strand", "rank_a": "gar_rank",
              "chrom_b": "mac_chrom", "start_b": "mac_start", "end_b": "mac_end", "strand_b": "mac_strand", "rank_b": "mac_rank",
              "focal_rel": "pair_strand_relation"}.get(c, c)] = t3[c].values
    wide["rbh"] = [int(x in rbh) for x in pairs]
    wide = pd.concat([wide, gs], axis=1)
    wide["pos_control_long_block_anchor"] = [int(x in pos) for x in pairs]
    for meas in ("id_global", "jaccard4"):
        q = pd.read_csv(p["quintiles_" + meas], sep="\t")[["Orthogroup", "q"]].rename(columns={"q": "quintile_" + meas})
        wide = wide.merge(q, on="Orthogroup", how="left")
        wide["quintile_" + meas] = wide["quintile_" + meas].fillna("no_quintile")
    leg = pd.read_csv(p["legacy_synteny_support"], sep="\t")[["Orthogroup", "nb_W3", "nb_W5", "nb_W10"]]
    wide = wide.merge(leg.rename(columns={c: "legacy_s7_" + c for c in ("nb_W3", "nb_W5", "nb_W10")}), on="Orthogroup", how="left")
    for W in s["windows"]:
        t = tab[tab.W == W].reset_index(drop=True)
        for c in WIDE_MEASURES:
            wide["%s_W%d" % (c, W)] = t[c].values
        wide["threshold_W%d" % W] = thr[W]
    assert len(wide) == len(P) and list(wide.Orthogroup) == list(P.Orthogroup)
    status["I002"] = dict(n_rows=len(wide), ids_identical_and_in_order=True)
    status["I003"] = dict(rbh_pairs_total=len(rbh), one_to_one_pairs_that_are_rbh=int(wide.rbh.sum()))
    status["I004"] = dict(synhit_rows=n_syn, blocks=n_blk, pairs_that_are_syntenic_hits=int(gs.gs_hit.sum()),
                          pairs_that_are_anchors=int(gs.gs_anchor.sum()), pos_control_pairs=len(pos))
    log("I003 RBH pairs %d; one-to-one pairs that are RBH %d" % (len(rbh), int(wide.rbh.sum())))
    log("I004 GENESPACE: %d pairs are syntenic hits, %d anchors, %d POS- control pairs" % (int(gs.gs_hit.sum()), int(gs.gs_anchor.sum()), len(pos)))

    # ---- I011 core counts, with and without the pairs flagged for excluded assembly intervals
    tab = tab.merge(wide[["Orthogroup", "rbh", "gs_hit", "gs_anchor", "quintile_id_global", "quintile_jaccard4", "id_global", "id_aligned",
                          "jaccard4", "coverage"]].rename(columns={"Orthogroup": "pair_id"}), on="pair_id", how="left")
    flagged = (tab.excluded_focal == 1) | (tab.excluded_window == 1)
    sets = [("all one-to-one pairs", None), ("without pairs flagged for excluded assembly intervals", ~flagged)]
    core_tab = pd.concat([analysis.class_counts(tab, lab, m) for lab, m in sets], ignore_index=True)
    oo = pd.concat([analysis.order_orientation_counts(tab, lab, m, s) for lab, m in sets], ignore_index=True)
    flags = []
    for W, d in tab.groupby("W"):
        for f in ("chr_end", "gap_in_window", "excluded_focal", "excluded_window", "noncorresponding_chrom"):
            for c in ("supported", "discordant", "unresolved"):
                flags.append(dict(W=W, flag=f, **{"class": c}, n_flagged=int(((d[f] == 1) & (d["class"] == c)).sum()),
                                  n_class=int((d["class"] == c).sum())))
        for f in ("tandem_a", "tandem_b"):
            for c in ("supported", "discordant", "unresolved"):
                flags.append(dict(W=W, flag=f + ">0", **{"class": c}, n_flagged=int(((d[f] > 0) & (d["class"] == c)).sum()),
                                  n_class=int((d["class"] == c).sum())))
    flags = pd.DataFrame(flags)

    # ---- I012 RBH x microsynteny, and GENESPACE x microsynteny, and the earlier s7 measure
    inter = []
    for lab, m in sets:
        d0 = tab if m is None else tab[m]
        for W, d in d0.groupby("W"):
            for ev, col in (("RBH", "rbh"), ("GENESPACE syntenic hit", "gs_hit"), ("GENESPACE anchor", "gs_anchor")):
                for v in (1, 0):
                    for c in ("supported", "discordant", "unresolved"):
                        inter.append(dict(pair_set=lab, W=W, evidence=ev, evidence_present=v, **{"class": c},
                                          n=int(((d[col] == v) & (d["class"] == c)).sum()), n_pairs=len(d)))
    inter = pd.DataFrame(inter)

    # ---- I013 support by divergence quintile (original quintile membership)
    quint = []
    for lab, m in sets:
        d0 = tab if m is None else tab[m]
        for meas in ("id_global", "jaccard4"):
            for (W, q), d in d0.groupby(["W", "quintile_" + meas]):
                n, nass = len(d), int((d["class"] != "unresolved").sum())
                k = int((d["class"] == "supported").sum())
                quint.append(dict(pair_set=lab, quintile_measure=meas, W=W, quintile=q, n_pairs=n, supported=k,
                                  discordant=int((d["class"] == "discordant").sum()), unresolved=n - nass,
                                  pct_supported_of_pairs=100.0 * k / n, pct_supported_of_assessable=100.0 * k / nass if nass else np.nan,
                                  median_shared_frac=float(d.shared_frac.median()),
                                  pct_order_fully_collinear_of_supported=100.0 * float((d[d["class"] == "supported"].order_frac == 1).mean()) if k else np.nan))
    quint = pd.DataFrame(quint)

    # ---- I014 divergence summary on the supported core (same statistics as the full set)
    div = [real.divergence_summary(0, "full set (original, unchanged)", P)]
    for W, d in tab.groupby("W"):
        for c in ("supported", "discordant", "unresolved"):
            div.append(real.divergence_summary(W, "class = %s" % c, d[d["class"] == c]))
        div.append(real.divergence_summary(W, "supported, without pairs flagged for excluded assembly intervals",
                                           d[(d["class"] == "supported") & ~flagged[d.index]]))
        for c in core.POSITION_CLASSES[:3]:
            div.append(real.divergence_summary(W, "position class = %s" % c, d[d["pos_class"] == c]))
    div = pd.DataFrame(div)

    # ---- I015 Pfam enrichment on the supported core, with the functions of s3
    E = real.Enrichment(p, P)
    enr_sum, enr_rows = [], []
    if E.missing:
        status["I015"] = dict(blocked=True, missing=E.missing)
    else:
        base = E.base
        for meas in ("id_global", "jaccard4"):
            df = base.copy()
            df["q"] = E.quintiles(df, meas)
            stored_q = pd.read_csv(p["quintiles_" + meas], sep="\t").set_index("Orthogroup").q
            same_q = bool((df.set_index("Orthogroup").q == stored_q.reindex(df.Orthogroup)).all())
            full_sig = {}
            for Q in ("Q5", "Q1"):
                R = E.run(df, "q", Q)
                orig = pd.read_csv(os.path.join(p["enrich_original_dir"], "enrich_%s_cov0.0_pfam_%s.tsv" % (meas, Q)), sep="\t")
                full_sig[Q] = set(R[R.fdr < 0.05].acc)
                enr_sum.append(dict(measure=meas, quintile=Q, pair_set="full set, recomputed here (check of the code path)", W=0, mode="original",
                                    n_pairs=len(df), n_tested=len(R), n_fdr05=len(full_sig[Q]),
                                    n_fdr05_original_file=int((orig.fdr < 0.05).sum()),
                                    same_families_as_original_file=bool(full_sig[Q] == set(orig[orig.fdr < 0.05].acc)),
                                    quintiles_equal_stored=same_q, recovered="", lost="", gained=""))
            for W, core_name, ccol, cval in [(W, n_, c_, v_) for W in s["windows"] for n_, c_, v_ in
                                             (("supported core", "class", "supported"),
                                              ("position-supported core", "pos_class", core.POSITION_CLASSES[0]))]:
                sup = set(tab[(tab.W == W) & (tab[ccol] == cval)].pair_id)
                for mode in ("original quintile membership", "quintiles re-ranked inside the core"):
                    c = df[df.Orthogroup.isin(sup)].copy()
                    if mode.startswith("quintiles re-ranked"):
                        c["q"] = E.quintiles(c, meas)
                    for Q in ("Q5", "Q1"):
                        R = E.run(c, "q", Q)
                        sig = set(R[R.fdr < 0.05].acc)
                        lost, gained = sorted(full_sig[Q] - sig), sorted(sig - full_sig[Q])
                        nm = lambda a: "%s (%s)" % (E.name.get(("Pfam", a), ""), a)        # noqa: E731
                        enr_sum.append(dict(measure=meas, quintile=Q, pair_set=core_name, W=W, mode=mode, n_pairs=len(c),
                                            n_tested=len(R), n_fdr05=len(sig), n_fdr05_original_file=len(full_sig[Q]),
                                            same_families_as_original_file=bool(sig == full_sig[Q]), quintiles_equal_stored=same_q,
                                            recovered="%d of %d" % (len(sig & full_sig[Q]), len(full_sig[Q])),
                                            lost="; ".join(nm(a) for a in lost), gained="; ".join(nm(a) for a in gained)))
                        R = R[R.fdr < 0.05].copy()
                        R.insert(0, "mode", mode)
                        R.insert(0, "pair_set", core_name)
                        R.insert(0, "W", W)
                        R.insert(0, "quintile", Q)
                        R.insert(0, "measure", meas)
                        R["significant_in_full_set"] = R.acc.isin(full_sig[Q]).astype(int)
                        enr_rows.append(R)
        status["I015"] = dict(blocked=False)
    enr_sum = pd.DataFrame(enr_sum)

    # ---- control distributions as frequency tables (the observations behind the figure, lossless)
    freq = ctrl.groupby(["W", "group", "n_partner_a", "n_partner_b", "shared"], dropna=False).size().reset_index(name="n_pairs")
    freq["shared_frac"] = freq.shared / freq[["n_partner_a", "n_partner_b"]].max(axis=1).replace(0, np.nan)
    side = ctrl[ctrl.block_direction.isin(["forward", "reversed"])].groupby(["W", "group"]).agg(
        n_direction_determined=("side_frac", "size"), mean_side_frac=("side_frac", "mean"),
        share_side_frac_1=("side_frac", lambda x: float((x == 1).mean())),
        share_order_frac_1=("order_frac", lambda x: float((x == 1).mean())),
        share_orientation_as_predicted=("orient_agree_direction", lambda x: float((x == 1).mean()))).reset_index()
    ctrl_sum = ctrl.groupby(["W", "group"]).agg(n=("shared", "size"), mean_shared=("shared", "mean"), median_shared_frac=("shared_frac", "median"),
                                                 p05_shared_frac=("shared_frac", lambda x: x.quantile(0.05)),
                                                 p95_shared_frac=("shared_frac", lambda x: x.quantile(0.95))).reset_index().merge(side, on=["W", "group"], how="left")

    posw = pd.DataFrame({"Orthogroup": P.Orthogroup.values, "gar_id": P.gar_id.values, "mac_id": P.mac_id.values})
    pos_core = []
    for W in s["windows"]:
        t = tab[tab.W == W].reset_index(drop=True)
        assert list(t.pair_id) == list(P.Orthogroup)
        for c in ("class", "pos_class", "pos_inside_interval", "pos_one_sided", "pos_offset", "pos_other_at_predicted", "imm_agree", "imm_n",
                  "adjacent_tandem", "block_direction"):
            posw["%s_W%d" % ({"class": "neighbourhood_class"}.get(c, c), W)] = t[c].values
        fl = ((t.excluded_focal == 1) | (t.excluded_window == 1)).values
        for lab, m in (("all one-to-one pairs", np.ones(len(t), bool)), ("without pairs flagged for excluded assembly intervals", ~fl)):
            d = t[m]
            nass = int((d["class"] != "unresolved").sum())
            rows4 = [("neighbourhood-supported (all, unchanged)", int((d["class"] == "supported").sum()))] + \
                    [(c, int((d["pos_class"] == c).sum())) for c in core.POSITION_CLASSES]
            for c, k in rows4:
                pos_core.append(dict(pair_set=lab, W=W, **{"class": c}, n=k, n_pairs=len(d), pct_of_pairs=100.0 * k / len(d), n_assessable=nass,
                                     pct_of_assessable=100.0 * k / nass if nass and c != "unresolved" else np.nan,
                                     primary_window=int(W == 5)))
    pos_core = pd.DataFrame(pos_core)
    # ---- I020 threshold sensitivity (reported, none chosen to maximise support)
    sens = scan[scan.group.isin(["observed", "POS-long-block-anchor", "NEG-pooled", "NEG-shifted-k1", "NEG-shifted-k2", "NEG-shifted-k3",
                                 "NEG-shifted-k5"]) & scan.threshold.isin([0.05, 0.2, 0.5, 0.8, 1.0])].copy()
    sens["pct_of_all"] = 100.0 * sens.share_all
    sens["pct_of_assessable"] = 100.0 * sens.share_assessable
    # ---- I024 pairs to inspect (execution work for another worker; no anchors built here)
    pc = {W: tab[tab.W == W].reset_index(drop=True) for W in s["windows"]}
    disc_all = np.all([pc[W]["class"].values == "discordant" for W in s["windows"]], axis=0)
    disc_any = np.any([pc[W]["class"].values == "discordant" for W in s["windows"]], axis=0)
    posd = {W: pc[W]["pos_class"].values == core.POSITION_CLASSES[1] for W in s["windows"]}
    pick = disc_any | np.any(list(posd.values()), axis=0)
    seqs = real.read_fasta(p["proteome_gar"])
    seqs.update(real.read_fasta(p["proteome_mac"]))
    pa_, pb_ = core.partner_arrays(A, B, pairs)
    insp = []
    for i in np.nonzero(pick)[0]:
        g, m = pairs[i]
        ai, bi = A.index[g], B.index[m]
        r = wide.iloc[i]
        reason = []
        if disc_all[i]:
            reason.append("neighbourhood-discordant in all three windows")
        elif disc_any[i]:
            reason.append("neighbourhood-discordant in window(s) " + ",".join(str(W) for W in s["windows"] if pc[W]["class"].values[i] == "discordant"))
        if any(posd[W][i] for W in s["windows"]):
            reason.append("position-discordant in window(s) " + ",".join(str(W) for W in s["windows"] if posd[W][i]))
        d = dict(Orthogroup=r.Orthogroup, reason="; ".join(reason), gar_id=g, mac_id=m, gar_default=r.gar_default, mac_default=r.mac_default,
                 gar_gene=D["gname"]["gar"][g], mac_gene=D["gname"]["mac"][m], gar_chrom=r.gar_chrom, gar_start=r.gar_start, gar_end=r.gar_end,
                 gar_strand=r.gar_strand, mac_chrom=r.mac_chrom, mac_start=r.mac_start, mac_end=r.mac_end, mac_strand=r.mac_strand,
                 len_gar=r.len_gar, len_mac=r.len_mac, id_global=r.id_global, jaccard4=r.jaccard4, rbh=r.rbh, gs_hit=r.gs_hit, gs_anchor=r.gs_anchor,
                 gs_block=r.gs_block, gs_block_anchors=r.gs_block_anchors, noncorresponding_chrom=r.noncorresponding_chrom,
                 excluded_focal=r.excluded_focal)
        for W in s["windows"]:
            t = pc[W].iloc[i]
            d.update({"class_W%d" % W: t["class"], "pos_class_W%d" % W: t["pos_class"], "shared_W%d" % W: t["shared"],
                      "n_partner_gar_W%d" % W: t["n_partner_a"], "pos_offset_W%d" % W: t["pos_offset"], "imm_agree_W%d" % W: t["imm_agree"]})
        for side, rng_ in (("left", range(ai - 1, max(A.lo[ai], ai - 10) - 1, -1)), ("right", range(ai + 1, min(A.hi[ai], ai + 11)))):
            hit = [n for n in rng_ if pa_[n] >= 0]
            n = hit[0] if hit else None
            d["gar_nearest_partnered_%s" % side] = A.ids[n] if n is not None else ""
            d["its_mac_partner_%s" % side] = B.ids[pa_[n]] if n is not None else ""
            d["its_mac_partner_position_%s" % side] = "%s:%d-%d" % (B.chrom[pa_[n]], B.start[pa_[n]], B.end[pa_[n]]) if n is not None else ""
        d["gar_protein"], d["mac_protein"] = seqs[g].rstrip("*"), seqs[m].rstrip("*")
        insp.append(d)
    insp = pd.DataFrame(insp)
    tick("joins and summaries")
    outs = [w(insp, out, "OTO_pairs_to_inspect.tsv"), w(sens, out, "OTO_threshold_sensitivity_%s.tsv" % real.DATE),
            w(posw, out, "OTO_pairs_position_%s.tsv.gz" % real.DATE),
            w(pos_core, out, "OTO_position_core_counts_%s.tsv" % real.DATE),
            w(pos_ctrl, out, "OTO_position_controls_%s.tsv" % real.DATE)]
    outs += [w(wide, out, "OTO_pairs_microsynteny_%s.tsv.gz" % real.DATE),
            w(scan, out, "OTO_threshold_scan_controls_%s.tsv" % real.DATE),
            w(ctrl_sum, out, "OTO_control_summary_%s.tsv" % real.DATE),
            w(freq, out, "OTO_control_observations_frequency_%s.tsv" % real.DATE),
            w(core_tab, out, "OTO_core_counts_%s.tsv" % real.DATE),
            w(oo, out, "OTO_order_orientation_of_core_%s.tsv" % real.DATE),
            w(flags, out, "OTO_edge_flags_by_class_%s.tsv" % real.DATE),
            w(inter, out, "OTO_rbh_genespace_intersection_%s.tsv" % real.DATE),
            w(quint, out, "OTO_support_by_divergence_quintile_%s.tsv" % real.DATE),
            w(div, out, "OTO_divergence_summary_core_%s.tsv" % real.DATE)]
    if len(enr_sum):
        outs.append(w(enr_sum, out, "OTO_pfam_enrichment_core_summary_%s.tsv" % real.DATE))
        outs.append(w(pd.concat(enr_rows, ignore_index=True), out, "OTO_pfam_enrichment_core_significant_%s.tsv" % real.DATE))
    tick("Pfam enrichment + writing tables")
    status["seconds"] = {T[i][0]: round(T[i][1] - T[i - 1][1], 1) for i in range(1, len(T))}
    status["seconds"]["total"] = round(T[-1][1] - T[0][1], 1)
    log("  [time] total %.1f s" % status["seconds"]["total"])
    status["thresholds"] = {str(k): v for k, v in thr.items()}
    status["settings"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in s.items()}
    status["inputs"] = {k: v for k, v in p.items()}
    with open(os.path.join(out, "OTO_run_status_%s.json" % real.DATE), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(status, fh, indent=1)
    return dict(wide=wide, tab=tab, ctrl=ctrl, scan=scan, thr=thr, core=core_tab, oo=oo, inter=inter, quint=quint, div=div,
                enr=enr_sum, status=status, outs=outs, ctrl_sum=ctrl_sum, freq=freq, flags=flags, pos_core=pos_core, pos_ctrl=pos_ctrl)
