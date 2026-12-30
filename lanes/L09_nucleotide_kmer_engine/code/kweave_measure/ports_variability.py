"""`measure variable-copies`: which copies and clusters differ most among the samples, and do the differences follow families?"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import ports, variability as V
from .ports_lowcall import _need, _tsv
from .runrecord import Run

EXPERIMENTAL = "[EXPERIMENTAL]"


def _add(sub, report_args):
    p = sub.add_parser("variable-copies", help="rank copies and clusters by how much their dosage varies among samples beyond the single-copy controls; "
                                               "test whether the variation follows families")
    p.add_argument("--targets", required=True, help="table target, readable (1/0), single_copy_control (1/0), words (number of marker words) [, cluster, family_id, further columns are carried along]")
    p.add_argument("--dosage", required=True, help="long table target, sample, dosage [, low_call]; or a wide table: target, then one column per sample (--wide)")
    p.add_argument("--wide", action="store_true")
    p.add_argument("--groups", help="table sample, family [, block]: full-sib families; block = pedigree component (the test then permutes the labels inside it, and the grade uses that test)")
    p.add_argument("--sample-col", dest="sample_col", default="sample")
    p.add_argument("--family-col", dest="family_col", default="family")
    p.add_argument("--block-col", dest="block_col", default="block")
    p.add_argument("--low", type=float, default=0.25, help="dosage under which a sample counts as low (used for n_low and the state table)")
    p.add_argument("--high", type=float, default=0.75, help="dosage from which a sample counts as carrying the copy (state table; between --low and --high: intermediate)")
    p.add_argument("--min-minor", dest="min_minor", type=int, default=3, help="samples that must carry a difference: needed under --low and from --high upwards; also the depth of the winsorising")
    p.add_argument("--max-missing", dest="max_missing", type=float, default=0.1)
    p.add_argument("--fdr", type=float, default=0.05)
    p.add_argument("--permutations", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20261228)
    p.add_argument("--out", required=True)


def cmd(a):
    T = _tsv(a.targets, dtype=str, keep_default_na=False)
    _need(T, ["target", "readable", "single_copy_control", "words"], "--targets")
    if T.target.duplicated().any():
        sys.exit(f"--targets: target id twice, first {T.target[T.target.duplicated()].iloc[0]}")
    if not 0 <= a.low < a.high:
        sys.exit("--low must be under --high")

    def yes(c):
        v = T[c].str.strip().str.lower()
        t, f = v.isin(["1", "1.0", "true", "yes"]), v.isin(["0", "0.0", "false", "no", ""])
        if not (t | f).all():
            sys.exit(f"--targets: column {c} holds {T[c][~(t | f)].iloc[0]!r}; 1 or 0 expected")
        return t.values
    readable, control, words = yes("readable"), yes("single_copy_control"), pd.to_numeric(T.words, errors="coerce").values
    if (words[np.isfinite(words)] < 0).any():
        sys.exit("--targets: negative number of words")
    words = np.where(words > 0, words, np.nan)
    d = _tsv(a.dosage, dtype={"target": str, "sample": str})
    if a.wide:
        _need(d, ["target"], "--dosage")
        w = d.set_index("target")
        extra = [c for c in w.columns if c in T.columns]
        if extra:
            sys.exit(f"--dosage --wide: column {extra[0]} is a column of --targets, not a sample")
    else:
        _need(d, ["target", "sample", "dosage"], "--dosage")
        if d.duplicated(["target", "sample"]).any():
            sys.exit("--dosage: a target x sample pair occurs twice")
        w = d.pivot(index="target", columns="sample", values="dosage")
    if w.index.duplicated().any():
        sys.exit("--dosage: a target occurs twice")
    unknown = ~w.index.isin(T.target)
    if unknown.any():
        sys.exit(f"--dosage: {int(unknown.sum())} target(s) not in --targets, first {w.index[unknown][0]}")
    S = [str(c) for c in w.columns]
    try:
        D = w.reindex(T.target).astype(float).values
    except ValueError as e:
        sys.exit(f"--dosage: a dosage is not a number ({e})")
    if (D[np.isfinite(D)] < 0).any() or np.isinf(D).any():
        sys.exit("--dosage: a dosage is negative or infinite")
    if a.min_minor < 1:
        sys.exit("--min-minor must be at least 1")
    if len(S) < max(8, 2 * a.min_minor + 2):
        sys.exit(f"--dosage: {len(S)} samples, at least {max(8, 2 * a.min_minor + 2)} needed")
    miss = 1 - np.isfinite(D).mean(1)
    usable = readable & np.isfinite(words) & (miss <= a.max_missing)
    DW = V.winsor(D, a.min_minor)
    try:
        e = V.excess(DW, words, control, usable)
    except ValueError as x:
        sys.exit(f"--targets: {x}")
    test = usable & ~control
    fam = blk = None
    if a.groups:
        g = _tsv(a.groups, dtype=str, keep_default_na=False)
        _need(g, [a.sample_col, a.family_col], "--groups")
        if g[a.sample_col].duplicated().any():
            sys.exit("--groups: a sample occurs twice")
        g = g.set_index(a.sample_col).reindex(S)
        if g[a.family_col].isna().any():
            sys.exit(f"--groups: {int(g[a.family_col].isna().sum())} sample(s) missing, first {g.index[g[a.family_col].isna()][0]}")
        fam = [f or f"(no family) {s}" for f, s in zip(g[a.family_col], S)]
        blk = list(g[a.block_col]) if a.block_col in g else None
    nan = lambda: np.full(len(T), np.nan)
    q, w2, Pf, Pb, qf = nan(), nan(), nan(), nan(), nan()
    q[test] = V.bh(e["P"][test])
    if fam and usable.any():
        w2[usable], Pf[usable] = V.families(DW[usable], fam, None, np.random.default_rng(a.seed), a.permutations)
        if blk:
            Pb[usable] = V.families(DW[usable], fam, blk, np.random.default_rng([a.seed, 1]), a.permutations)[1]
        Pg = Pb if blk else Pf                                      # the P that grades: inside the blocks when they are declared
        qf[test] = V.bh(Pg[test])
        cut = np.nanmax(np.where(qf <= a.fdr, Pg, np.nan)) if (qf <= a.fdr).any() else -1.0
        cs = w2[control & usable]
        limit = float(np.quantile(cs[np.isfinite(cs)], 0.95)) if np.isfinite(cs).any() else np.nan
        with np.errstate(invalid="ignore"):
            fol_all = usable & (Pg <= cut) & (w2 > limit)
    K = V.dosage_classes(D)
    with np.errstate(invalid="ignore"):
        nlow, nhigh = (D < a.low).sum(1), (D >= a.high).sum(1)
    ends = usable & (nlow >= a.min_minor) & (nhigh >= a.min_minor)
    pcut = np.nanmax(np.where(q <= a.fdr, e["P"], np.nan)) if (q <= a.fdr).any() else -1.0
    beyond = usable & (e["P"] <= pcut)                              # the same limit for controls and targets
    n_lev, gain = np.zeros(len(T), int), nan()
    wide = usable & (e["P"] <= a.fdr)                               # one test per copy; the levels are the second condition, so q is not asked for here
    for i in np.flatnonzero(ends & wide):
        n_lev[i], gain[i] = V.separate_levels(D[i])
    two = ends & wide & (n_lev >= 2)
    fol = test & fol_all if fam else np.zeros(len(T), bool)
    why = np.select([~readable, ~np.isfinite(words), miss > a.max_missing], ["target not readable", "number of words not given", "too many samples without a dosage"], "")
    G = {"1": "1 two states, follows families", "2": "2 two states, families not shown", "3": "3 graded, follows families", "4": "4 spread above the controls only", "5": "5 no difference shown"}
    grade = np.select([control, ~usable, two & fol, two, fol, test & beyond], ["control", "not assessable", G["1"], G["2"], G["3"], G["4"]], G["5"])
    minor = np.where(usable, np.minimum(nlow, nhigh) / np.maximum(e["n"], 1), np.nan)
    R = pd.DataFrame(dict(target=T.target, grade=grade, reason=why, samples=e["n"], n_low=nlow, n_high=nhigh, low_and_present=np.where(~usable, "", np.where(ends, "yes", "no")), separate_levels=np.where(ends & wide, n_lev.astype(str), ""), levels_BIC_gain=gain, minor_state_share=minor, dosage_median=e["median"],
                          dosage_sd=e["sd"], technical_sd=e["technical_sd"], excess_sd=np.where(usable, e["excess_sd"], np.nan), P_excess=e["P"], q_excess=q, words_outside_controls=e["words_outside_controls"],
                          n_near_0=K[:, 0], n_about_half=K[:, 1], n_about_one=K[:, 2], n_above=K[:, 3], family_share=w2, P_family=Pf, P_family_within_block=Pb, q_family=qf))
    R.insert(1, "rank", "")
    R = pd.concat([R, T.drop(columns=["target"])], axis=1)
    o = R.assign(_k=np.where(test, 0, 1), _e=-R.excess_sd.fillna(-1)).sort_values(["_k", "grade", "_e", "target"]).index
    R.loc[[i for i in o if test[i]], "rank"] = np.arange(1, test.sum() + 1).astype(str)
    R = R.loc[o]
    cc = control & usable
    bg = [(s, int((m & cc).sum()), int((m & test).sum())) for s, m in [("low and present samples", ends), ("spread beyond the controls (same P limit)", beyond), ("two states", two)]
          + ([("family P under the same limit", Pg <= cut), ("follows families (P and share above 95 % of the controls)", fol_all)] if fam else [])]
    B = pd.DataFrame([dict(sign=n, controls_with_sign=x, controls=int(cc.sum()), share_controls=x / cc.sum(), share_controls_upper95=V.upper95(x, int(cc.sum())), targets_with_sign=y, targets=int(test.sum()),
                           share_targets=y / max(1, test.sum())) for n, x, y in bg])
    cl = None
    if "cluster" in T:
        rows = []
        for c, x in R[(R.cluster != "") & (R.grade != "control")].groupby("cluster", sort=False):
            u = x[x.grade != "not assessable"]
            ix = T.index[(T.cluster == c).values & test]
            v = u[u.grade.str[0].isin(["1", "2", "3"])]
            tot = np.sum(D[ix], axis=0) if len(ix) else np.full(len(S), np.nan)
            full = np.isfinite(tot)                                  # a sample without a value for one copy has no sum
            sm = tot[full] if full.any() else np.array([np.nan])
            top = u.sort_values(["excess_sd", "target"], ascending=[False, True]).target.iloc[0] if len(u) else ""        # equal values: smallest id
            rows.append(dict(cluster=c, copies_given=len(x), copies_assessed=len(u), copies_variable=len(v), share_variable=len(v) / len(u) if len(u) else np.nan,
                             copies_two_states=int(u.grade.str[0].isin(["1", "2"]).sum()), copies_two_states_following_families=int((u.grade.str[0] == "1").sum()),
                             copies_graded_following_families=int((u.grade.str[0] == "3").sum()), minor_state_share_max=u.minor_state_share.max(),
                             excess_sd_mean=u.excess_sd.mean(), excess_sd_max=u.excess_sd.max(), top_copy=top, samples_summed=int(full.sum()), summed_dosage_median=np.median(sm), summed_dosage_min=np.min(sm), summed_dosage_max=np.max(sm),
                             state="ASSESSED" if len(u) else V.NA))
        cl = pd.DataFrame(rows)
        if len(cl):
            cl = cl.sort_values(["copies_two_states_following_families", "copies_two_states", "excess_sd_mean", "cluster"], ascending=[False, False, False, True], na_position="last")
            cl.insert(1, "rank", ["" if s == V.NA else str(i + 1) for i, s in enumerate(cl.state)])
    mk = R.index[R.grade.str[0].isin(["1", "2"])]
    with np.errstate(invalid="ignore"):
        st = np.where(~np.isfinite(D[mk]), "NA", np.where(D[mk] < a.low, "low", np.where(D[mk] >= a.high, "present", "intermediate")))
    M = pd.DataFrame(st, columns=S)
    M.insert(0, "target", T.target.values[mk])
    M.insert(1, "grade", R.grade.loc[mk].values)
    run = Run("variable-copies", a.out, dict(targets=a.targets, dosage=a.dosage, groups=a.groups),
              {k: v for k, v in vars(a).items() if k not in ("out", "mcmd", "targets", "dosage", "groups", "cmd")}, EXPERIMENTAL)
    run.extra = ["# dosage of the copy's own words relative to single-copy controls; low = these words are rare in the sample: a missing copy or a diverged one, not decided here",
                 f"# controls {e['n_controls']}; smallest possible P_excess {1 / (e['n_controls'] + 1):.3g}; log SD per log word {e['slope']:.3f}",
                 "# family_share = omega squared between declared families; q_family over every assessed copy, from " + ("the P inside the declared blocks" if fam and blk else "P_family") + (f"; a copy follows families when also its share is above {limit:.3f}, the 95 % limit of the controls" if fam else "; NOT RUN: --groups not given"),
                 f"# two states = low and present samples, spread beyond the controls (P_excess <= --fdr), and separate levels better than one continuous distribution (BIC gain of {V.LEVELS_BIC:g} or more)",
                 "# a two-state copy can be scored in these samples; it says nothing about a trait",
                 "# rank: by grade, then by excess_sd"]
    run.warn_draws(e["n_controls"], np.isfinite(e["P"][test]).sum(), alpha=a.fdr, what="q_excess (each single-copy control is one draw)")
    if fam and usable.any():
        run.warn_draws(a.permutations, np.isfinite(Pg[test]).sum(), V.orderings(fam, blk), alpha=a.fdr, what="q_family")
    run.write(R, "COPIES_RANKED.tsv")
    if cl is not None:
        run.write(cl, "CLUSTERS_RANKED.tsv")
    run.write(M, "TWO_STATE_COPIES_BY_SAMPLE.tsv")
    run.write(B, "CONTROL_BACKGROUND.tsv")
    run.close()
    print(R.grade.value_counts().sort_index().to_string())
    print(B.to_string(index=False))


ports.register("variable-copies", _add, cmd)
