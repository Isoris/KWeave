"""Multi-marker evidence and the combined measurement status.

Input: a long measurement table, one row per (benchmark, object_id, channel, fish_id) with dosage, lo, hi, state,
n_regions, n_words; and a channel table that gives, per channel, its estimator family ('word_dosage' or 'mapped_depth'),
its dependence block (channels that count the same reference positions, or a subset / an overlapping re-reading of them,
are ONE block and count as ONE piece of evidence), and a label for the named state.

Nothing is averaged across channels. The combined status is a NAMED state:
    NOT_ASSESSABLE        no channel gives a decided class
    SINGLE_BLOCK          one dependence block only: no second piece of evidence exists
    CONCORDANT            >= 2 blocks, all decided blocks in the same class
    DISAGREEMENT          >= 2 blocks in different classes; the name lists every block with its class, e.g.
                          'diagnostic copy words represented; mapped CDS depth depleted'
Dosage is not copy number; 'not observed' means absence of reference words, never a deletion.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WORD_CLASS_FROM_STATE = {
    "presence": "represented", "low": "reduced", "absent": "not observed", "ambiguous": "undecided",
    "not resolvable": "not assessable", "insufficient coverage": "not assessable",
}
DECIDED = ("represented", "reduced", "not observed", "depleted")


def class_from_value(v, estimator_family, cut_low=0.25, cut_high=0.75):
    """Class of a channel that has a point value and no state call (mapped depth, strict-policy columns): lane cuts."""
    if v is None or not np.isfinite(v):
        return "not assessable"
    if v >= cut_high:
        return "represented"
    if v >= cut_low:
        return "reduced"
    return "depleted" if estimator_family == "mapped_depth" else "not observed"


def channel_class(row, estimator_family, has_state, cut_low=0.25, cut_high=0.75, min_regions=3):
    """(class, basis). A word channel with a state call uses the state (interval-based rule of the lane / kweave02); a
    channel without a state call uses the point value; a word channel below min_regions is 'not assessable'."""
    nr = row.get("n_regions")
    if estimator_family == "word_dosage" and nr is not None and np.isfinite(nr) and nr < min_regions:
        return "not assessable", f"fewer than {min_regions} regions"
    st = row.get("state")
    if has_state and isinstance(st, str) and st:
        return WORD_CLASS_FROM_STATE.get(st, "not assessable"), "state call (interval rule)"
    return class_from_value(row.get("dosage"), estimator_family, cut_low, cut_high), "point value against the lane cuts"


def multi_marker_evidence(meas, channels, cuts=(0.25, 0.75), min_regions=3):
    """Long evidence table: the measurement rows + channel metadata + class. `channels` columns: benchmark, channel,
    estimator_family, dependence_block, block_label, block_primary (bool), has_state, shares_reads_with, shares_words_with,
    source."""
    ch = channels.set_index(["benchmark", "channel"])
    rows = meas.merge(channels, on=["benchmark", "channel"], how="inner", validate="many_to_one")
    cls, basis = [], []
    for r in rows.to_dict("records"):
        c, b = channel_class(r, r["estimator_family"], bool(r["has_state"]), cuts[0], cuts[1], min_regions)
        cls.append(c)
        basis.append(b)
    rows["channel_class"] = cls
    rows["class_basis"] = basis
    rows["independent_confirmation"] = np.where(rows.block_primary.astype(bool), "counts as one piece of evidence (block primary)",
                                                "NOT an independent confirmation (same dependence block as the primary)")
    del ch
    return rows


def combined_status(ev):
    """One row per (benchmark, object_id, fish_id). Never an average: `values_by_block` lists the block values side by
    side, `combined_status` is one of the four named kinds and `combined_state_name` the readable name."""
    out = []
    for (b, o, f), g in ev.groupby(["benchmark", "object_id", "fish_id"], sort=False):
        blocks = []
        for blk, gb in g.groupby("dependence_block", sort=False):
            prim = gb[gb.block_primary.astype(bool)]
            p = prim.iloc[0] if len(prim) else gb.iloc[0]
            decided = [c for c in gb.channel_class if c in DECIDED]
            blocks.append(dict(block=blk, label=p.block_label, cls=p.channel_class, value=p.dosage, family=p.estimator_family,
                               n_channels=len(gb), within_block_disagreement=len(set(decided)) > 1,
                               classes_in_block=";".join(f"{c}:{k}" for c, k in zip(gb.channel, gb.channel_class))))
        dec = [x for x in blocks if x["cls"] in DECIDED]
        classes = {("depleted/not observed" if x["cls"] in ("depleted", "not observed") else x["cls"]) for x in dec}
        if not dec:
            kind, name = "NOT_ASSESSABLE", "no channel gives a decided class"
        elif len(dec) == 1:
            kind, name = "SINGLE_BLOCK", f"{dec[0]['label']} {dec[0]['cls']} (no second dependence block is assessable)"
        elif len(classes) == 1:
            kind, name = "CONCORDANT", "; ".join(f"{x['label']} {x['cls']}" for x in dec)
        else:
            kind, name = "DISAGREEMENT", "; ".join(f"{x['label']} {x['cls']}" for x in dec)
        out.append(dict(
            benchmark=b, object_id=o, fish_id=f, combined_status=kind, combined_state_name=name,
            n_channels=len(g), n_dependence_blocks=len(blocks), n_blocks_decided=len(dec),
            n_estimator_families_decided=len({x["family"] for x in dec}),
            n_independent_pieces_of_evidence=len(dec),
            n_channels_not_independent=int(len(g) - len(blocks)),
            any_within_block_disagreement=any(x["within_block_disagreement"] for x in blocks),
            values_by_block="; ".join(f"{x['label']}={x['value']:.4f}" if np.isfinite(x["value"]) else f"{x['label']}=NA" for x in blocks),
            classes_by_block="; ".join(f"{x['label']}: {x['cls']}" for x in blocks),
            classes_by_channel=" | ".join(x["classes_in_block"] for x in blocks),
            averaged_across_channels="no (incompatible estimators are never averaged)"))
    return pd.DataFrame(out)


def channel_correlation(meas, min_fish=8):
    """Empirical dependence between the channels of one object across fish: Spearman rho per (benchmark, object, channel
    pair). Descriptive: a high rho between two channels of one dependence block is expected by construction; between
    blocks it shows that the blocks are not independent confirmations either (same reads, same copy)."""
    from scipy.stats import spearmanr
    out = []
    for (b, o), g in meas.groupby(["benchmark", "object_id"], sort=False):
        w = g.pivot_table(index="fish_id", columns="channel", values="dosage", aggfunc="first")
        cols = list(w.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                x = w[[cols[i], cols[j]]].dropna()
                if len(x) < min_fish or x[cols[i]].nunique() < 3 or x[cols[j]].nunique() < 3:
                    continue
                rho, p = spearmanr(x[cols[i]], x[cols[j]])
                out.append(dict(benchmark=b, object_id=o, channel_a=cols[i], channel_b=cols[j], n_fish=len(x),
                                spearman_rho=round(float(rho), 4), p_value_fish_as_units=float(p)))
    return pd.DataFrame(out)
