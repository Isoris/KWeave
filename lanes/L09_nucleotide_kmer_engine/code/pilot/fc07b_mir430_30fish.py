"""PREPARED, NOT RUN (author, 2026-11-30: the 30-fish miR-430 figure is postponed, the CPU is busy).
One command makes the 30-fish miR-430 table and figure from the EXISTING counts: the historical jellyfish dumps of the W25 pilot
(original read policy: all primary reads, duplicates included, no base-quality filter). No read pass, no CRAM, no WSL.

  python fc07b_mir430_30fish.py            table + figure
  python fc07b_mir430_30fish.py --table    table only

Per fish: the engine's frozen-panel dosage (gate.fish_report) for the junction, hairpin and spacer word classes under BOTH available
control sets (the W25 genome-wide unique words; their subset inside BUSCO single-copy genes), both zero rules, NEG- control-to-control
rows, bootstrap of the denominator, GC-class support, the control gate. The BUSCO CDS word set itself is not in the dumps (the dumps
hold the W25 words only): written as unavailable with that reason in every row. Estimands: hairpin equivalents (junction and hairpin
words x 924 assembled hairpins) and unit equivalents (spacer words x 348 assembled units): never converted into one another.
Figure: one panel per estimand, fish ordered by the junction estimate, both control sets as two marker shapes, zeros kept (filled)
and zeros excluded (open), bootstrap interval of the denominator as a bar, NEG- control rows on their own panel (expected 1).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, r"F:\data\_WL_GFC_SD_closure_2026-11-29\L16_kmer_three_fish_pilot\code")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import nkmer  # noqa: E402
from nkmer import core, gate  # noqa: E402
import w25_formula as W  # noqa: E402
import fc07b_three_fish as T3  # noqa: E402  (panel, control-set subset, platform lookup)

DUMPS = r"D:\worklines_2026-11-26\W25_miR430_seed_test\kmer\counts"
SHEET = r"F:\data\manuscript_ready\_worklines_2026-11-26\W25_miR430_blocks\RESULTS\SEED_WGS_SUMMARY.tsv"
OUT = os.path.join(T3.OUT, "mir430_30fish")
POLICY = "minQ=0|drop=0x900|duplicates included (historical jellyfish dumps)"


def table():
    os.makedirs(OUT, exist_ok=True)
    P, ks = T3.load()
    ct = (P.set == "control").to_numpy()
    pn = P[P.set == "panel"]
    ak = pd.read_csv(T3.ARRAY_KMERS, sep="\t").set_index("kmer").first_pos0_in_array
    words = pd.DataFrame(dict(kmer_int=ks[~ct], word_class=pn["class"].to_numpy(), multiplicity=pn.array_count.to_numpy(),
                              gc_count=pn.gcb.to_numpy(), pos0=ak.reindex(pn.kmer).to_numpy().astype(np.int64)))
    cgc = P.gcb.to_numpy()[ct]
    inside, gene, _rec = T3.busco_gene_subset(P, ks)
    est, neg, gates, side = [], [], [], []
    for f in sorted(os.listdir(DUMPS)):
        if not f.endswith(".counts.txt"):
            continue
        fish = f.split(".")[0].split("_")[0]
        c = W.read_jellyfish_dump(os.path.join(DUMPS, f), P)
        r = gate.fish_report(fish, words, c[~ct], {"W25_genome_unique_words": (cgc, c[ct]),
                                                   "W25_controls_inside_BUSCO_miniprot_genes": (cgc[inside], c[ct][inside], gene[inside])},
                             T3.K, T3.UNITS, read_source="full", policy=POLICY, n_boot=200, panel_version=T3.PANEL_VERSION,
                             platform=T3.platform_of(fish),
                             unavailable_control_sets={"BUSCO_miniprot_both_haplotypes (CDS words)": "its words are not in the historical dumps"})
        led = r["ledger"]
        for cid, why in (("C09", "the dumps hold one read policy (duplicates included)"), ("C10", "the dumps hold one read policy (no base-quality filter)"),
                         ("C11", "no depth pass in this table"), ("C12", "no depth pass in this table"), ("C13", "full decode only"),
                         ("C15", "frozen array panel: no copy incidence"), ("C16", "frozen array panel: no copy incidence"),
                         ("C17", "frozen array panel: no copy incidence"), ("C19", "no long reads for the cohort fish")):
            led.not_tested(cid, why)
        led.run("C14", "code\\tests", "fixture control")
        led.run("C18", "I_control_set_BUSCO_gene_subset_record.json")
        gates.append(gate.check_gate(led))
        est.append(r["estimates"])
        neg.append(r["neg"])
        side.append(r["side_by_side"])
    E, N = pd.concat(est, ignore_index=True), pd.concat(neg, ignore_index=True)
    if os.path.exists(SHEET):
        E = nkmer.attach_sample_sheet(E, pd.read_csv(SHEET, sep="\t"), columns=("family",))
    kw = dict(sep="\t", index=False, lineterminator="\n")
    E.to_csv(os.path.join(OUT, "MIR430_30fish_engine_estimates.tsv"), **kw)
    N.to_csv(os.path.join(OUT, "MIR430_30fish_NEG_rows.tsv"), **kw)
    pd.concat(side, ignore_index=True).to_csv(os.path.join(OUT, "MIR430_30fish_control_sets_side_by_side.tsv"), **kw)
    pd.concat(gates, ignore_index=True).to_csv(os.path.join(OUT, "MIR430_30fish_control_gate.tsv"), **kw)
    return E, N


def figure(E, N):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Arial", "font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    e = E[E.estimator == "ratio_of_sums"]
    order = e[(e.target == "junction") & (e.control_set == "W25_genome_unique_words")].sort_values("estimate")["sample"].tolist()
    x = {s: i for i, s in enumerate(order)}
    fig, ax = plt.subplots(3, 1, figsize=(10, 11), gridspec_kw={"height_ratios": [1.2, 1.2, 0.8]})
    style = {"W25_genome_unique_words": ("o", "#2f7fc1", "genome-wide unique words"),
             "W25_controls_inside_BUSCO_miniprot_genes": ("s", "#2a9d8f", "control words inside BUSCO single-copy genes")}
    for a, (cls, ylab) in zip(ax[:2], (("junction", "hairpin equivalents\n(junction words x 924 assembled hairpins)"),
                                       ("spacer", "unit equivalents\n(spacer words x 348 assembled units)"))):
        for cs, (mk, col, lab) in style.items():
            g = e[(e.target == cls) & (e.control_set == cs)]
            xs = g["sample"].map(x) + (0.15 if mk == "s" else -0.15)
            a.vlines(xs, g.boot_lo, g.boot_hi, color=col, lw=1)
            a.scatter(xs, g.estimate_zeros_kept, marker=mk, color=col, s=28, label=f"{lab}, zero-count controls kept")
            a.scatter(xs, g.estimate_zeros_excluded, marker=mk, facecolor="white", edgecolor=col, s=28, label=f"{lab}, zero-count controls excluded")
        a.set_xticks(range(len(order)))
        a.set_xticklabels(order, rotation=90, fontsize=8)
        a.set_ylabel(ylab)
        a.legend(frameon=False, fontsize=9, loc="upper left")
    n = N[N.target.str.startswith("NEG-control_split")]
    for cs, (mk, col, lab) in style.items():
        g = n[n.control_set == cs]
        ax[2].scatter(g["sample"].map(x) + (0.15 if mk == "s" else -0.15), g.estimate, marker=mk, color=col, s=12, label=f"NEG- control part / other parts, {lab}")
    ax[2].axhline(1, color="#2b2f33", lw=0.8)
    ax[2].set_xticks(range(len(order)))
    ax[2].set_xticklabels(order, rotation=90, fontsize=8)
    ax[2].set_ylabel("NEG- control ratio\n(expected 1)")
    ax[2].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("miR-430 dosage in 30 fish: estimates, not validated copy numbers", x=0.02, ha="left", fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"MIR430_30fish_engine_2026-11-30.{ext}"), dpi=450, bbox_inches="tight")


if __name__ == "__main__":
    E_, N_ = table()
    if "--table" not in sys.argv:
        figure(E_, N_)
    print("written to", OUT)
