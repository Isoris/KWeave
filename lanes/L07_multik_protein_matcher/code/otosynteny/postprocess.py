"""Two additions computed from the per-pair table, without repeating the 17,614-pair run.

1. Exact check of OTO.I001. The run compared the recomputed J4 with the stored column as parsed by the default
   pandas float reader, which is not round-trip exact (differences of one unit in the last place). Here the stored
   text is converted with Python float(), which is exact, and compared again.
2. Block direction relative to the chromosome pair. Which strand a chromosome was assembled on is arbitrary, so
   'reversed' alone says nothing about an inversion. For every (Gar chromosome, Mac chromosome) pair with at least
   20 supported pairs the majority direction is taken as the chromosome-pair direction; a supported pair whose local
   block runs the other way is 'opposite to its chromosome pair' (a local inversion candidate, still conserved order).
"""
import csv
import json
import os

import numpy as np
import pandas as pd

from . import real, core


def run(out, paths=None):
    p = dict(real.PATHS, **(paths or {}))
    wide = pd.read_csv(os.path.join(out, "OTO_pairs_microsynteny_%s.tsv.gz" % real.DATE), sep="\t", keep_default_na=False, na_values=["NA"])
    # ---- 1. exact J4 check
    with open(p["pairs"], encoding="utf-8") as fh:
        stored = {r["Orthogroup"]: float(r["jaccard4"]) for r in csv.DictReader(fh, delimiter="\t")}
    P = pd.read_csv(p["pairs"], sep="\t", usecols=["Orthogroup", "gar_id", "mac_id"])
    j4 = real.reproduce_j4(P, p)
    st = np.array([stored[o] for o in P.Orthogroup])
    exact = dict(n=len(P), n_equal=int((j4 == st).sum()), max_abs_difference=float(np.abs(j4 - st).max()),
                 note="stored text converted with float(); exact comparison")
    # ---- 2. direction relative to the chromosome pair
    rows, per_pair = [], {}
    Wref = max(core.SETTINGS["windows"])
    ref = wide[(wide["class_W%d" % Wref] == "supported") & wide["block_direction_W%d" % Wref].isin(["forward", "reversed"])]
    cnt = ref.groupby(["gar_chrom", "mac_chrom", "block_direction_W%d" % Wref]).size().unstack(fill_value=0)
    for c in ("forward", "reversed"):
        if c not in cnt.columns:
            cnt[c] = 0
    cnt["n"] = cnt.forward + cnt.reversed
    cnt["chromosome_pair_direction"] = np.where(cnt.n < 20, "too_few_pairs", np.where(cnt.forward >= cnt.reversed, "forward", "reversed"))
    chrom = cnt.reset_index()[["gar_chrom", "mac_chrom", "forward", "reversed", "n", "chromosome_pair_direction"]]
    cdir = {(a, b): d for a, b, d in zip(chrom.gar_chrom, chrom.mac_chrom, chrom.chromosome_pair_direction)}
    for W in core.SETTINGS["windows"]:
        d = wide[wide["class_W%d" % W] == "supported"]
        rel = []
        for a, b, bd in zip(d.gar_chrom, d.mac_chrom, d["block_direction_W%d" % W]):
            cd = cdir.get((a, b), "too_few_pairs")
            if bd not in ("forward", "reversed"):
                rel.append("block direction mixed")
            elif cd == "too_few_pairs":
                rel.append("chromosome pair with too few pairs")
            else:
                rel.append("same as its chromosome pair" if bd == cd else "opposite to its chromosome pair (local inversion candidate)")
        per_pair[W] = pd.Series(rel, index=d.Orthogroup)
        for k, n in pd.Series(rel).value_counts().items():
            rows.append(dict(W=W, relation=k, n=int(n), denominator=len(d), pct=100.0 * n / len(d), note="supported pairs, all one-to-one pairs"))
    rel = pd.DataFrame(rows).sort_values(["W", "relation"])
    extra = pd.DataFrame({"Orthogroup": wide.Orthogroup})
    for W in core.SETTINGS["windows"]:
        extra["direction_vs_chromosome_pair_W%d" % W] = extra.Orthogroup.map(per_pair[W]).fillna("not supported")
    outs = []
    for df, name in ((rel, "OTO_block_direction_vs_chromosome_pair"), (chrom, "OTO_chromosome_pair_directions"),
                     (extra, "OTO_pairs_direction_vs_chromosome_pair")):
        path = os.path.join(out, "%s_%s.tsv" % (name, real.DATE))
        df.to_csv(path, sep="\t", index=False, na_rep="NA", lineterminator="\n")
        outs.append(path)
    # ---- 3. position-supported share by original divergence quintile (identity primary, Jaccard complementary)
    pp = os.path.join(out, "OTO_pairs_position_%s.tsv.gz" % real.DATE)
    if os.path.exists(pp):
        pos = pd.read_csv(pp, sep="\t", keep_default_na=False, na_values=["NA"])
        q = wide[["Orthogroup", "quintile_id_global", "quintile_jaccard4"]].merge(pos, on="Orthogroup")
        qr = []
        for meas, role in (("id_global", "primary"), ("jaccard4", "complementary")):
            for W in core.SETTINGS["windows"]:
                for qq, d in q.groupby("quintile_" + meas):
                    k = int((d["pos_class_W%d" % W] == core.POSITION_CLASSES[0]).sum())
                    ns = int((d["neighbourhood_class_W%d" % W] == "supported").sum())
                    qr.append(dict(quintile_measure=meas, role=role, W=W, primary_window=int(W == 5), quintile=qq, n_pairs=len(d),
                                   neighbourhood_supported=ns, position_supported=k,
                                   position_discordant=int((d["pos_class_W%d" % W] == core.POSITION_CLASSES[1]).sum()),
                                   pct_position_supported_of_pairs=100.0 * k / len(d),
                                   pct_neighbourhood_supported_of_pairs=100.0 * ns / len(d)))
        path = os.path.join(out, "OTO_position_support_by_divergence_quintile_%s.tsv" % real.DATE)
        pd.DataFrame(qr).to_csv(path, sep="\t", index=False, na_rep="NA", lineterminator="\n")
        outs.append(path)
    sp = os.path.join(out, "OTO_run_status_%s.json" % real.DATE)
    with open(sp, encoding="utf-8") as fh:
        status = json.load(fh)
    status["I001_exact"] = exact
    with open(sp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(status, fh, indent=1)
    return dict(exact=exact, relation=rel, chrom=chrom, outs=outs)
