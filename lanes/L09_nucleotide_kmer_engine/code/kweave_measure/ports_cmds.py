"""Commands of the rows ported after the measurement line: WL59 relationships, WL04 depth dosage, WL38 cohort audit,
L130 unit words, WL01 array words (k-mer side). Registered into `measure` through ports.register."""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pandas as pd

from . import defaults as DF, ports
from .runrecord import Run

EXPERIMENTAL = "[EXPERIMENTAL]"


def _read(p):
    return None if not p else pd.read_csv(p, sep="\t", comment="#")


# ------------------------------------------------------------------------------------------------ WL59 relationships
def _add_relationships(sub, report_args):
    p = sub.add_parser("relationships", help="two-group relationships of a unit table: containment, profiles, composition, "
                                             "held-out classifier, leave-outs (port of WL59)")
    p.add_argument("--dosage", required=True, help="long table sample, unit, dosage [, state]")
    p.add_argument("--unit-col", dest="unit_col", default="unit"); p.add_argument("--value-col", dest="value_col", default="dosage")
    p.add_argument("--state-col", dest="state_col", default="state")
    p.add_argument("--absent-states", dest="absent_states", default="supported absence,absent,NOT_FOUND")
    p.add_argument("--two-groups", dest="two_groups", required=True, help="column of --groups that holds the two groups")
    p.add_argument("--group-names", dest="group_names", required=True, help="A,B: the two values of that column (A = the group whose "
                   "absences may contain those of B)")
    p.add_argument("--train-col", dest="train_col", help="column of --groups: 1 = training individual (the rest are held out)")
    p.add_argument("--label-variable-col", dest="label_variable_col", help="column of --groups that defined the labels (leakage check)")
    p.add_argument("--layers", help="unit table: unit + one column per exclusion layer (block, OG, architecture ...; ';' lists)")
    p.add_argument("--gate", help="gate table(s) of the units (nkmer gate rows): numbers are ESTIMATED unless C11-C19 passed")
    p.add_argument("--cut", type=float, default=0.5); p.add_argument("--permutations", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20261206)
    report_args(p)
    p.add_argument("--out", required=True)


def cmd_relationships(args):
    from . import relationships as RL
    d = _read(args.dosage).rename(columns={args.sample_col: "sample", args.unit_col: "unit", args.value_col: "dosage"})
    g = _read(args.groups)
    if g is None or args.two_groups not in g.columns:
        sys.exit(f"--groups with the column {args.two_groups!r} is needed")
    sc = args.sample_col if args.sample_col in g.columns else g.columns[0]
    g[sc] = g[sc].astype(str)
    groups = dict(zip(g[sc], g[args.two_groups].astype(str)))
    names = tuple(args.group_names.split(","))
    if len(names) != 2:
        sys.exit("--group-names A,B (two values)")
    train = dict(zip(g[sc], g[args.train_col].astype(str).isin(["1", "True", "true", "yes"]))) if args.train_col else None
    lv = dict(zip(g[sc], pd.to_numeric(g[args.label_variable_col], errors="coerce"))) if args.label_variable_col else None
    gate = _read(args.gate)
    label, why = RL.gate_label(gate)
    out = RL.run(d, groups, names, train=train, layers=_read(args.layers), label_variable=lv, cut=args.cut, n_perm=args.permutations,
                 seed=args.seed, state_col=args.state_col, absent=tuple(args.absent_states.split(",")))
    run = Run("relationships", args.out, dict(dosage=args.dosage, groups=args.groups, layers=args.layers, gate=args.gate,
                                             sampling=args.sampling),
              dict(groups=names, cut=args.cut, permutations=args.permutations, seed=args.seed, number_state=label), EXPERIMENTAL)
    fam = dict(zip(g[sc], g[args.family_col].astype(str))) if args.family_col in g.columns else {}
    s, _ = DF.sampling_statement(_read(args.sampling), d["sample"].astype(str), [fam.get(x, "") for x in d["sample"].astype(str)])
    run.extra = [f"# number state: {label} ({why})", f"# sampling: {s}",
                 "# readings are descriptive: containment of absence patterns is not ancestry; classifier separation is not function"]
    if "containment" in out and out["containment"].share_null_ge_observed.notna().all():
        n = d["sample"].astype(str).drop_duplicates().map(groups).value_counts()
        nA, nB = (int(n.get(x, 0)) for x in names)
        run.warn_draws(args.permutations, 1, math.comb(nA + nB, nA), corrected=False, what="containment, share_null_ge_observed read as P = (1 + k) / (permutations + 1)")
    for k, t in out.items():
        t = t.copy()
        t.insert(0, "number_state", label)
        run.write(t, f"RELATIONSHIPS_{k}.tsv")
    e = d.rename(columns={"unit": "target", "dosage": "estimate"})
    from .cli import _common_report
    _common_report(run, e, args, "estimate", "target", "sample")
    run.close()
    print(f"number state {label}: {why}")
    for k in ("containment", "classifier"):
        if k in out:
            print(out[k].to_string(index=False))


ports.register("relationships", _add_relationships, cmd_relationships)


# ------------------------------------------------------------------------------------------------ WL04 depth dosage
def _add_depth(sub, report_args):
    p = sub.add_parser("depth-dosage", help="depth-based cluster dosage per individual and MAPQ setting (port of WL04 K6)")
    p.add_argument("--depth", required=True, help="long table sample, setting, interval_id, depth (mean depth over the interval)")
    p.add_argument("--intervals", required=True, help="interval_id, kind (background|neg|cluster|copy), cluster, n_assembled "
                   "[, contig, start0, end: 0-based half-open]")
    p.add_argument("--permissive", help="setting name of the permissive column (e.g. q0)"); p.add_argument("--strict", help="e.g. q20")
    p.add_argument("--sv-calls", dest="sv_calls", help="declared SV calls: sample, contig, start0, end, svtype, genotype (lookup only)")
    report_args(p)
    p.add_argument("--out", required=True)


def cmd_depth(args):
    from . import depthdosage as DD
    dep, iv = _read(args.depth), _read(args.intervals)
    T, C = DD.depth_dosage(dep, iv)
    run = Run("depth-dosage", args.out, dict(depth=args.depth, intervals=args.intervals, sv_calls=args.sv_calls, groups=args.groups),
              dict(permissive=args.permissive, strict=args.strict), EXPERIMENTAL)
    run.extra = ["# unit: depth / median single-copy background depth (copy equivalents per haploid genome); never copy number",
                 "# every setting (MAPQ) is reported side by side"]
    run.write(T, "DEPTH_DOSAGE_per_individual.tsv")
    run.write(C, "DEPTH_RATIO_per_copy.tsv", extra=["# per-copy ratios are not copy-specific (cross-mapping)"])
    run.write(DD.summaries(T, args.permissive, args.strict), "DEPTH_DOSAGE_summary.tsv")
    cl = iv[iv.kind == "cluster"]
    orth = None
    if {"contig", "start0", "end"} <= set(cl.columns) and len(cl):
        sv = DD.sv_lookup(_read(args.sv_calls), cl, sorted(T["sample"].astype(str).unique()))
        run.write(sv, "ORTHOGONAL_SV_LOOKUP.tsv")
        orth = sv.groupby("cluster").orthogonal_check.first().reset_index()
        args.orthogonal = os.path.join(args.out, "_orthogonal_from_sv.tsv")
        orth.to_csv(args.orthogonal, sep="\t", index=False)
    neg = T[T.cluster == "NEG-"].assign(control_kind="single_copy", estimate=lambda x: x.dosage_gene_sum)
    e = T[T.cluster != "NEG-"].rename(columns={"cluster": "target", "dosage_gene_sum": "estimate", "background_depth": "control_depth"})
    e["estimator"] = "depth_gene_sum"
    e["normalisation"] = "median depth of single-copy background intervals"
    from .cli import _common_report
    for q, x in e.groupby("setting"):
        _common_report(run, x, args, "estimate", "target", "sample", controls_tbl=neg[neg.setting == q], extra_name=f"_{q}")
    run.close()
    print(DD.summaries(T, args.permissive, args.strict).to_string(index=False))


ports.register("depth-dosage", _add_depth, cmd_depth)


# ------------------------------------------------------------------------------------------------ WL38 cohort audit + PAV
def _add_cohort(sub, report_args):
    p = sub.add_parser("cohort-audit", help="one estimate across settings: agreement (ICC, Bland-Altman), mixture modes with BIC, "
                                            "their bootstrap and NEG- / POS- calibration (port of WL38 / L31)")
    p.add_argument("--estimates", required=True, help="long table sample, setting, estimate [, target]")
    p.add_argument("--setting-col", dest="setting_col", default="setting"); p.add_argument("--value-col", dest="value_col", default="estimate")
    p.add_argument("--target-col", dest="target_col", default="target")
    p.add_argument("--target", help="the target to audit when the table holds several")
    p.add_argument("--primary", required=True, help="setting of record (the others are compared with it)")
    p.add_argument("--boot", type=int, default=1000); p.add_argument("--sims", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20261201)
    report_args(p)
    p.add_argument("--out", required=True)
    p = sub.add_parser("pav", help="presence / absence state per unit and sample from region counts, with the false-absence "
                                   "calibration on each sample's own control words (port of WL38 / L31 s6_s7)")
    p.add_argument("--regions", required=True, help="unit, sample, region, num, den [, setting, control_depth]")
    p.add_argument("--controls", help="control words: sample, word, gene, count, expected (POS- of the calibration)")
    p.add_argument("--neg", help="NEG- absent words: sample, word, count, expected")
    p.add_argument("--cut", type=float, default=0.25); p.add_argument("--min-regions", dest="min_regions", type=int, default=3)
    p.add_argument("--interval", choices=("left-out", "resample"), default="left-out", help="left-out: one region left out at a time, "
                   "t limits; resample: regions drawn again (earlier rule, too narrow under about 20 regions)")
    p.add_argument("--nb", type=int, default=200); p.add_argument("--draws", type=int, default=200)
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--state-rule", dest="state_rule", default="pav", choices=["pav", "kw01"],
                   help="rule calibrated on the control words: pav (WL38 / L31) or kw01 (WL57 / L130: presence / low / absent ...)")
    p.add_argument("--min-expected-obs", dest="min_expected_obs", type=float, default=30.0, help="kw01 rule only")
    report_args(p)
    p.add_argument("--out", required=True)


def cmd_cohort(args):
    from . import cohortaudit as CA
    t = _read(args.estimates).rename(columns={args.sample_col: "sample", args.setting_col: "setting", args.value_col: "estimate"})
    if args.target and args.target_col in t.columns:
        t = t[t[args.target_col].astype(str) == args.target]
    t["sample"] = t["sample"].astype(str)
    M = t.pivot_table(index="sample", columns="setting", values="estimate", aggfunc="mean")
    if args.primary not in M.columns:
        sys.exit(f"--primary {args.primary!r} is not a setting of the table ({list(M.columns)})")
    complete = M.notna().all(1)
    Mc = M[complete]
    if len(Mc) < 5:
        sys.exit(f"cohort-audit needs >= 5 samples with a value at every setting; {len(Mc)} have one")
    S, P, ic, prof, ba = CA.agreement(Mc, args.primary)
    run = Run("cohort-audit", args.out, dict(estimates=args.estimates, groups=args.groups, sampling=args.sampling),
              dict(primary=args.primary, boot=args.boot, sims=args.sims, seed=args.seed, target=args.target,
                   sampling="bootstrap: samples resampled with replacement (boot draws, numpy default_rng(seed + 3)); "
                            "calibration: simulated cohorts of the same n (sims per cell, numpy default_rng(seed + 5))"),
              EXPERIMENTAL)
    run.extra = [f"# samples with a value at every setting: {len(Mc)} of {len(M)} (the rest not assessed, listed in "
                 "COHORT_AUDIT_not_assessed.tsv)",
                 "# a k = 2 mixture is a pattern in the estimates, not a genotype class; association with inversions belongs to ScanWeave"]
    run.write(S.reset_index(), "SETTING_AGREEMENT_spearman.tsv")
    run.write(P.reset_index(), "SETTING_AGREEMENT_pearson.tsv")
    run.write(pd.DataFrame([dict(n_samples=len(Mc), n_settings=Mc.shape[1], **ic)]), "SETTING_AGREEMENT_ICC.tsv")
    run.write(prof, "SETTING_SPREAD_per_sample.tsv")
    run.write(ba, "BLAND_ALTMAN_vs_primary.tsv")
    run.write(pd.DataFrame(dict(sample=M.index[~complete], reason="no value at one or more settings (not assessed, never 0)")),
              "COHORT_AUDIT_not_assessed.tsv")
    x = Mc[args.primary].to_numpy(float)
    BT, memb, choice = CA.mixture(x, list(Mc.index), seed=args.seed, n_boot=args.boot)
    run.write(BT, "MIXTURE_BIC.tsv", extra=[f"# bootstrap BIC choice over {args.boot} resamples: {choice}"])
    run.write(memb, "MIXTURE_membership.tsv")
    run.write(CA.persistence(Mc, args.primary, seed=args.seed), "MIXTURE_persistence_over_settings.tsv")
    if args.sims:
        run.warn_draws(args.sims, 1, corrected=False, what="p_parametric of the NEG- cells")
        run.write(CA.bic_calibration(x, seed=args.seed, sims=args.sims), "MIXTURE_NEG_POS_calibration.tsv",
                  extra=["# each cell judged alone; NEG- rule: rate <= 0.05, POS- rule: rate >= 0.80 (lane rules)"])
    e = t[t.setting == args.primary].rename(columns={args.target_col: "target"}) if args.target_col in t.columns else \
        t[t.setting == args.primary].assign(target=args.target or "target")
    from .cli import _common_report
    _common_report(run, e, args, "estimate", "target", "sample")
    run.close()
    print(BT.round(3).to_string(index=False))


def cmd_pav(args):
    from . import cohortaudit as CA, estimate as E
    R = _read(args.regions).rename(columns={args.sample_col: "sample"})
    R["sample"] = R["sample"].astype(str)
    if "setting" not in R.columns:
        R["setting"] = "default"
    rows = []
    for (q, u, s), d in R.groupby(["setting", "unit", "sample"], sort=False):
        seed = E.cell_seed(args.seed, q, u, s, args.cut, "pav")
        rng = np.random.default_rng(seed)
        g = d.groupby("region")[["num", "den"]].sum()
        r, lo, hi, rr = CA.unit_stats(g.num.to_numpy(), g.den.to_numpy(), rng, args.nb, args.interval)
        rows.append(dict(setting=q, unit=u, sample=s, n_regions=int((g.den > 0).sum()), dosage=r, lo=lo, hi=hi,
                         n_regions_below_cut=int((np.asarray(rr) < args.cut).sum()),
                         pav_state=CA.pav_state(r, lo, hi, rr, int((g.den > 0).sum()), args.cut, args.min_regions),
                         control_depth=d["control_depth"].median() if "control_depth" in d.columns else np.nan,
                         raw_value=float(g.num.sum()), normalisation="ratio of sums over regions: num / den",
                         cell_seed=f"{args.seed}|{q}|{u}|{s}|{args.cut}|pav"))
    out = pd.DataFrame(rows)
    run = Run("pav", args.out, dict(regions=args.regions, controls=args.controls, neg=args.neg, groups=args.groups),
              dict(interval=args.interval, cut=args.cut, min_regions=args.min_regions, nb=args.nb, draws=args.draws, seed=args.seed,
                   sampling="interval: one region left out at a time, t limits, or (--interval resample) regions resampled with replacement (nb draws), seed per cell = [seed, sha256(setting|unit|sample|cut|pav)]; "
                            "calibration: pseudo-units drawn without replacement from the control genes (draws per size)"),
              EXPERIMENTAL)
    run.extra = ["# 'supported absence' = reference words not observed in that sample; never a deletion call",
                 f"# state boundary cut {args.cut} is the lane's PROPOSAL; every setting is reported side by side"]
    run.write(out, "PAV_STATES.tsv")
    if args.controls and args.neg:
        c, n = _read(args.controls), _read(args.neg)
        cal = []
        for s in sorted(set(c["sample"].astype(str)) & set(out["sample"])):
            cs, ns = c[c["sample"].astype(str) == s], n[n["sample"].astype(str) == s]
            rng = np.random.default_rng(E.cell_seed(args.seed, "false_absence", s))
            t = CA.false_absence(cs["count"].to_numpy(), cs["expected"].to_numpy(), cs["gene"].astype(str).to_numpy(),
                                 ns["count"].to_numpy(), ns["expected"].to_numpy(), rng, draws=args.draws, cut=args.cut, method=args.interval,
                                 min_regions=args.min_regions, state_rule=args.state_rule,
                                 min_expected_obs=args.min_expected_obs)
            t.insert(0, "sample", s)
            cal.append(t)
        if cal:
            run.write(pd.concat(cal, ignore_index=True), "PAV_FALSE_ABSENCE_calibration.tsv",
                      extra=["# POS- cells: a called absence is a false absence; NEG- cell: a called presence is a false presence"])
    else:
        run.extra.append("# false-absence calibration NOT_RUN: --controls and --neg not given")
    e = out[out.setting == out.setting.iloc[0]].rename(columns={"unit": "target", "dosage": "estimate", "pav_state": "state"})
    from .cli import _common_report
    _common_report(run, e, args, "estimate", "target", "sample")
    run.close()
    print(out.groupby(["setting", "pav_state"]).size().to_string())


ports.register("cohort-audit", _add_cohort, cmd_cohort)
ports.register("pav", lambda sub, ra: None, cmd_pav)


# ------------------------------------------------------------------------------------------------ WL73 copy words
def _add_copywords(sub, report_args):
    p = sub.add_parser("copy-words", help="per copy x individual: copy-specific and shared words apart, share found, dosage, "
                                          "testability (port of WL73)")
    p.add_argument("--incidence", required=True, help="word, copy [, mult] (nkmer marker_copy_incidence.tsv or your own)")
    p.add_argument("--counts", required=True, help="sample, word, count, expected (expected = multiplicity x control depth)")
    p.add_argument("--min-count", dest="min_count", type=int, default=1)
    p.add_argument("--min-expected-obs", dest="min_expected_obs", type=float, default=30.0)
    p.add_argument("--cut", type=float, default=0.25)
    report_args(p)
    p.add_argument("--out", required=True)


def cmd_copywords(args):
    from . import copywords as CW
    inc, cnt = _read(args.incidence), _read(args.counts)
    for t, cols, n in ((inc, ["word", "copy"], "--incidence"), (cnt, ["sample", "word", "count", "expected"], "--counts")):
        miss = [c for c in cols if c not in t.columns]
        if miss:
            sys.exit(f"{n}: missing column(s) {miss}")
    out, unknown = CW.copy_word_table(inc, cnt, args.min_count, args.min_expected_obs, args.cut)
    run = Run("copy-words", args.out, dict(incidence=args.incidence, counts=args.counts, groups=args.groups),
              dict(min_count=args.min_count, min_expected_obs=args.min_expected_obs, cut=args.cut), EXPERIMENTAL)
    run.extra = ["# copy-specific and shared words are reported apart (never pooled); 'NOT_FOUND' = reference words not observed",
                 f"# words in --counts without an incidence row (ignored): {len(unknown)}"]
    run.write(out, "COPY_WORDS_per_copy_x_individual.tsv")
    e = out[out.word_class == "copy_specific"].rename(columns={"copy": "target", "dosage": "estimate"})
    if len(e):
        from .cli import _common_report
        _common_report(run, e, args, "estimate", "target", "sample")
    run.close()
    print(out.groupby(["word_class", "state"]).size().to_string())


ports.register("copy-words", _add_copywords, cmd_copywords)


# ------------------------------------------------------------------------------------------------ WL01 array controls (k-mer side)
def _add_arrays(sub, report_args):
    p = sub.add_parser("array-controls", help="controls of array / tandem targets: context separability (C21), off-locus mask "
                                              "(C22), repeat-embedded mask check (C23), saturation (C24) (port of the WL01 k-mer side)")
    p.add_argument("--word-occurrences", dest="word_occurrences", help="word, target, n_in_locus, n_off_locus (C22)")
    p.add_argument("--context-words", dest="context_words", help="target, word, source (target | context) (C21)")
    p.add_argument("--mask-counts", dest="mask_counts", help="set (POS | NEG), n_masked, n_total (C23)")
    p.add_argument("--marker-counts", dest="marker_counts", help="sample, target, multiplicity, count, expected (C24)")
    p.add_argument("--max-neg-masked", dest="max_neg_masked", type=float, default=0.01)
    p.add_argument("--saturation-tolerance", dest="sat_tol", type=float, default=0.2)
    p.add_argument("--out", required=True)


def cmd_arrays(args):
    from . import controls as CT
    run = Run("array-controls", args.out, dict(word_occurrences=args.word_occurrences, context_words=args.context_words,
                                               mask_counts=args.mask_counts, marker_counts=args.marker_counts),
              dict(max_neg_masked=args.max_neg_masked, saturation_tolerance=args.sat_tol), EXPERIMENTAL)
    states = []
    if args.word_occurrences:
        kept, dropped, summ = CT.off_locus_words(_read(args.word_occurrences))
        run.write(kept, "C22_words_kept.tsv")
        run.write(dropped, "C22_words_dropped_off_locus.tsv")
        run.write(summ, "C22_off_locus_summary.tsv")
        states.append(("C22", CT.RUN, ""))
    else:
        states.append(("C22", CT.NOT_RUN, "--word-occurrences not given"))
    if args.context_words:
        cw = _read(args.context_words)
        tw = {t: set(d[d.source == "target"].word.astype(str)) for t, d in cw.groupby("target")}
        xw = {t: set(d[d.source == "context"].word.astype(str)) for t, d in cw.groupby("target")}
        run.write(CT.context_separability(tw, xw), "C21_context_separability.tsv")
        states.append(("C21", CT.RUN, ""))
    else:
        states.append(("C21", CT.NOT_RUN, "--context-words not given"))
    if args.mask_counts:
        mk = _read(args.mask_counts).set_index("set")
        r = CT.mask_checks(int(mk.loc["POS", "n_masked"]), int(mk.loc["POS", "n_total"]), int(mk.loc["NEG", "n_masked"]),
                           int(mk.loc["NEG", "n_total"]), args.max_neg_masked)
        run.write(pd.DataFrame([r]), "C23_mask_check.tsv")
        states.append(("C23", r["state"], r["reason"]))
    else:
        states.append(("C23", CT.NOT_RUN, "--mask-counts not given"))
    if args.marker_counts:
        run.write(DF.saturation_check(_read(args.marker_counts), tol=args.sat_tol), "C24_saturation.tsv")
        states.append(("C24", CT.RUN, ""))
    else:
        states.append(("C24", CT.NOT_RUN, "--marker-counts not given"))
    st = pd.DataFrame(states, columns=["control_id", "state", "reason"])
    run.write(st, "ARRAY_CONTROLS_state.tsv", extra=["# NOT_RUN can never pass"])
    run.close()
    print(st.to_string(index=False))


ports.register("array-controls", _add_arrays, cmd_arrays)
