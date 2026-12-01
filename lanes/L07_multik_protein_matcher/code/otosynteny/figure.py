"""Supplementary figure of the one-to-one microsynteny validation (OTO.I016) + its source data.

Reads only the tables written by run_real.run. House rules applied: 10 in wide, 450 dpi, text 11-13 pt, every
colour named beside its mark (no numbered key), control groups written with their NEG- / POS- prefix, violins
for distributions, PNG + PDF. Colours are the Okabe-Ito set (chosen for colour-vision deficiency); the three
windows keep the same colour in every panel, the three classes keep theirs.
"""
import os

import numpy as np
import pandas as pd

DATE = "2026-11-29"
WCOL = {3: "#0072B2", 5: "#E69F00", 10: "#CC79A7"}
CCOL = {"supported": "#56B4E9", "discordant": "#D55E00", "unresolved": "#999999"}
INK, GRID = "#222222", "#DDDDDD"
VIOLIN_GROUPS = ["observed", "POS-long-block-anchor", "NEG-shifted-k1", "NEG-shifted-k2", "NEG-shifted-k5", "NEG-shifted-k10",
                 "NEG-shifted-k20", "NEG-mismatched-same-chromosome", "NEG-mismatched-other-chromosome", "NEG-permuted-gene-order"]
VIOLIN_NAMES = {"observed": "observed one-to-one pairs", "POS-long-block-anchor": "POS- anchors of long GENESPACE blocks",
                "NEG-shifted-k1": "NEG- partner shifted 1 gene", "NEG-shifted-k2": "NEG- partner shifted 2 genes",
                "NEG-shifted-k5": "NEG- partner shifted 5 genes", "NEG-shifted-k10": "NEG- partner shifted 10 genes",
                "NEG-shifted-k20": "NEG- partner shifted 20 genes", "NEG-mismatched-same-chromosome": "NEG- random partner, same chromosome",
                "NEG-mismatched-other-chromosome": "NEG- random partner, other chromosome", "NEG-permuted-gene-order": "NEG- gene order permuted"}
ALL_SET = "all one-to-one pairs"


def _rd(out, stem):
    return pd.read_csv(os.path.join(out, "%s_%s.tsv" % (stem, DATE)), sep="\t", na_values=["NA"], keep_default_na=False)


def make(out, W_violin=5):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "xtick.labelsize": 11, "ytick.labelsize": 11,
                         "font.family": "DejaVu Sans", "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42, "svg.fonttype": "none"})
    freq, scan = _rd(out, "OTO_control_observations_frequency"), _rd(out, "OTO_threshold_scan_controls")
    corec, quint, oo = _rd(out, "OTO_core_counts"), _rd(out, "OTO_support_by_divergence_quintile"), _rd(out, "OTO_order_orientation_of_core")
    thr = scan[scan.chosen == 1].groupby("W").threshold.first().to_dict()
    src = []
    fig = plt.figure(figsize=(10, 11.4))
    gsA = fig.add_gridspec(1, 1, left=0.37, right=0.97, top=0.955, bottom=0.715)
    gsB = fig.add_gridspec(1, 2, left=0.085, right=0.97, top=0.615, bottom=0.415, wspace=0.62)
    gsC = fig.add_gridspec(1, 2, left=0.085, right=0.97, top=0.285, bottom=0.07, wspace=0.95)

    def style(ax, grid="x"):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis=grid, color=GRID, lw=0.8)
        ax.set_axisbelow(True)

    # ---- A: violins of the shared-neighbour fraction, observed versus controls
    ax = fig.add_subplot(gsA[0, 0])
    f = freq[(freq.W == W_violin) & freq.shared_frac.notna()]
    groups = [g for g in VIOLIN_GROUPS if g in set(f.group)]
    data = [np.repeat(f[f.group == g].shared_frac.values, f[f.group == g].n_pairs.values) for g in groups]
    ypos = np.arange(len(groups))[::-1]
    vp = ax.violinplot(data, positions=ypos, vert=False, widths=0.85, showextrema=False, bw_method=0.15)
    for body, g in zip(vp["bodies"], groups):
        body.set_facecolor("#444444" if g == "observed" else "#BBBBBB")
        body.set_edgecolor(INK)
        body.set_linewidth(0.6)
        body.set_alpha(1.0)
    for y, d, g in zip(ypos, data, groups):
        q = np.percentile(d, [25, 50, 75])
        ax.plot([q[0], q[2]], [y, y], color=INK, lw=2.2, solid_capstyle="round", zorder=3)
        ax.plot([q[1]], [y], "o", ms=6, mfc="white", mec=INK, mew=1.4, zorder=4)
        src.append(dict(panel="A", series=g, x="shared_frac median (p25-p75)", y=q[1], y_low=q[0], y_high=q[2], n=len(d), denominator=len(d),
                        note="window +-%d genes; observations = OTO_control_observations_frequency" % W_violin))
    ax.axvline(thr[W_violin], color=WCOL[W_violin], lw=1.6, ls=(0, (4, 2)))
    ax.text(thr[W_violin] + 0.012, len(groups) - 0.52, "proposed threshold %.2f" % thr[W_violin], color=INK, ha="left", va="center", fontsize=11)
    ax.set_yticks(ypos)
    ax.set_yticklabels([VIOLIN_NAMES[g] for g in groups])
    ax.set_ylim(-0.6, len(groups) - 0.2)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("shared neighbours / neighbours with a one-to-one partner (window ±%d genes)" % W_violin)
    ax.set_title("A  Neighbourhood content: observed pairs against controls (white dot = median, bar = quartiles)", loc="left", x=-0.6)
    style(ax)

    # ---- B: share of control pairs called supported at the chosen threshold, by control and window
    ax = fig.add_subplot(gsB[0, 0])
    order = ["NEG-shifted-k1", "NEG-shifted-k2", "NEG-shifted-k3", "NEG-shifted-k5", "NEG-shifted-k10", "NEG-shifted-k20", "NEG-shifted-k50",
             "NEG-mismatched-same-chromosome", "NEG-mismatched-other-chromosome", "NEG-permuted-gene-order"]
    short = ["shift 1", "shift 2", "shift 3", "shift 5", "shift 10", "shift 20", "shift 50", "random, same chr.", "random, other chr.", "order permuted"]
    c = scan[scan.chosen == 1]
    XR = [7.7, 9.3, 10.9]
    for W, col in WCOL.items():
        d = c[c.W == W].set_index("group").reindex(order)
        y = 100 * d.share_assessable.values
        ax.plot(range(7), y[:7], "-o", color=col, lw=2, ms=6, mec="white", mew=1)
        ax.plot(XR, y[7:], "o", color=col, ms=6, mec="white", mew=1)
        ax.text(0.15 if W != 3 else 0.15, y[0] - (0 if W == 10 else 0), "", fontsize=1)
        for g, v, n in zip(order, y, d.n_assessable.values):
            src.append(dict(panel="B", series="window +-%d" % W, x=g, y=v, y_low=np.nan, y_high=np.nan, n=np.nan, denominator=n,
                            note="percent of assessable control pairs called supported at threshold %.2f" % thr[W]))
    for (W, col), ly in zip(WCOL.items(), (78, 64, 50)):
        ax.plot([7.0, 7.8], [ly, ly], "-o", color=col, lw=2, ms=6, mec="white", mew=1)
        ax.text(8.1, ly, "window ±%d" % W, color=INK, fontsize=11, va="center")
    ax.set_xticks(list(range(7)) + XR)
    ax.set_xticklabels(["1", "2", "3", "5", "10", "20", "50", "same\nchr.", "other\nchr.", "order\nperm."])
    ax.set_xlim(-0.5, 11.6)
    ax.set_xlabel("NEG- controls: partner shifted by 1-50 genes; random\npartner (same / other chromosome); gene order permuted")
    ax.set_ylabel("controls called supported (%)")
    ax.set_ylim(-3, 103)
    ax.set_title("B  Controls called supported at the threshold", loc="left", x=-0.12)
    style(ax, "y")

    # ---- C: classes per window
    ax = fig.add_subplot(gsB[0, 1])
    d = corec[corec.pair_set == ALL_SET]
    Ws = sorted(WCOL)
    for i, W in enumerate(Ws):
        left = 0.0
        for cls in ("supported", "discordant", "unresolved"):
            r = d[(d.W == W) & (d["class"] == cls)].iloc[0]
            ax.barh(i, r.pct_of_pairs, left=left, color=CCOL[cls], edgecolor="white", lw=1.5, height=0.42)
            left += r.pct_of_pairs
            src.append(dict(panel="C", series=cls, x="window +-%d" % W, y=r.pct_of_pairs, y_low=np.nan, y_high=np.nan, n=r.n, denominator=r.n_pairs,
                            note="percent of all one-to-one pairs; threshold %.2f" % thr[W]))
        s_, di, un = (d[(d.W == W) & (d["class"] == k)].iloc[0] for k in ("supported", "discordant", "unresolved"))
        ax.text(50, i, "supported %s (%.1f%%)" % (format(int(s_.n), ","), s_.pct_of_pairs), ha="center", va="center", color=INK, fontsize=11)
        ax.text(100, i + 0.27, "discordant %s, unresolved %s" % (format(int(di.n), ","), format(int(un.n), ",")), ha="right", va="top", color=INK, fontsize=11)
    ax.set_yticks(range(len(Ws)))
    ax.set_yticklabels(["window ±%d\nthreshold %.2f" % (W, thr[W]) for W in Ws])
    ax.set_ylim(len(Ws) - 0.3, -0.45)
    ax.set_xlim(0, 100)
    ax.set_xlabel("one-to-one pairs (%%), n = %s" % format(int(d.n_pairs.iloc[0]), ","))
    ax.set_title("C  Microsynteny classes (blue = supported)", loc="left", x=-0.3)
    ax.text(0.0, 1.02, "", transform=ax.transAxes)
    style(ax)

    # ---- D: support by sequence-divergence quintile
    ax = fig.add_subplot(gsC[0, 0])
    q = quint[(quint.pair_set == ALL_SET) & (quint.quintile_measure == "id_global")]
    qs = ["Q1", "Q2", "Q3", "Q4", "Q5", "no_quintile"]
    lo = 100.0
    ends = {}
    for W, col in WCOL.items():
        d = q[q.W == W].set_index("quintile").reindex(qs)
        y = d.pct_supported_of_pairs.values
        ax.plot(range(5), y[:5], "-o", color=col, lw=2, ms=6, mec="white", mew=1)
        ax.plot([5], y[5:], "o", color=col, ms=6, mec="white", mew=1)
        lo = min(lo, np.nanmin(y))
        ends[W] = y[5]
        for k, v, n, sup in zip(qs, y, d.n_pairs.values, d.supported.values):
            src.append(dict(panel="D", series="window +-%d" % W, x=k, y=v, y_low=np.nan, y_high=np.nan, n=sup, denominator=n,
                            note="percent of pairs of the original identity quintile that are supported"))
    lo = np.floor(lo - 1)
    for (W, col), ly in zip(WCOL.items(), _spread([ends[W] for W in WCOL], (100 - lo) * 0.09)):
        ax.text(5.22, ly, "window ±%d" % W, color=INK, fontsize=11, va="center")
    ax.set_xticks(range(6))
    ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4", "Q5", "none"])
    ax.set_ylim(lo, 100.4)
    ax.set_xlim(-0.3, 7.6)
    ax.set_xlabel("identity quintile of the pair (Q1 most conserved,\nQ5 most divergent; none = pair without a quintile)")
    ax.set_ylabel("supported pairs (%)")
    ax.set_title("D  Support by sequence-identity quintile", loc="left", x=-0.2)
    style(ax, "y")

    # ---- E: order and orientation among the supported pairs, each on its own
    ax = fig.add_subplot(gsC[0, 1])
    meas = [("order_fully_collinear (order_frac = 1)", "gene order fully collinear\n(forward or reversed)"),
            ("orientation: all shared neighbours as the block direction predicts", "strand of every shared\nneighbour as predicted"),
            ("side_frac = 1 (focal pair sits at the matching position)", "focal pair at the\nmatching position"),
            ("opposite to its chromosome pair (local inversion candidate)", "block runs opposite to its\nchromosome pair (local inversion)")]
    o = oo[oo.pair_set == ALL_SET]
    rel = _rd(out, "OTO_block_direction_vs_chromosome_pair").rename(columns={"relation": "measure"})
    o = pd.concat([o, rel], ignore_index=True)
    for j, (m, lab) in enumerate(meas):
        for W, col in WCOL.items():
            r = o[(o.W == W) & (o.measure == m)].iloc[0]
            yy = j + {3: -0.29, 5: 0.0, 10: 0.29}[W]
            ax.plot([0, r.pct], [yy, yy], color=col, lw=4, solid_capstyle="butt")
            ax.text(r.pct + 1.5, yy, "±%d: %.1f%%" % (W, r.pct), va="center", ha="left", fontsize=11, color=INK)
            src.append(dict(panel="E", series="window +-%d" % W, x=m, y=r.pct, y_low=np.nan, y_high=np.nan, n=r.n, denominator=r.denominator, note=r.note))
    ax.set_yticks(range(len(meas)))
    ax.set_yticklabels([lab for _, lab in meas])
    ax.set_xlim(0, 150)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(len(meas) - 0.4, -0.6)
    ax.set_xlabel("supported pairs (%)")
    ax.set_title("E  Order and orientation of supported pairs", loc="left", x=-0.75)
    style(ax)

    png = os.path.join(out, "FIG_OTO_one_to_one_microsynteny_%s.png" % DATE)
    pdf = os.path.join(out, "FIG_OTO_one_to_one_microsynteny_%s.pdf" % DATE)
    fig.savefig(png, dpi=450)
    fig.savefig(pdf)
    plt.close(fig)
    sd = os.path.join(out, "FIG_OTO_one_to_one_microsynteny_source_data_%s.tsv" % DATE)
    pd.DataFrame(src).to_csv(sd, sep="\t", index=False, na_rep="NA", lineterminator="\n")
    return [png, pdf, sd]


def _spread(values, gap):
    """label positions near the values, at least `gap` apart, order kept"""
    idx = np.argsort(values)
    out = np.array(values, float)
    prev = -np.inf
    for i in idx:
        out[i] = max(out[i], prev + gap)
        prev = out[i]
    return list(out)
