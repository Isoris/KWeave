"""kweave_measure commands: `python nkmer_cli.py measure <command> --help`.

Measurement line (WL57 / WL58):
  controls          inventory of the default controls and their state for a target table (C01-C27)
  identifiability   marker multiplicity matrix, rank, equivalence classes, leave-copy-out / leave-set-out (no reads)
  estimate          unit dosage per sample from region numerators / denominators; keyed per-cell bootstrap; states
  calibrate         sensitivity grid and dosage calibration from the user's own control counts (planted pseudo-copies)
  passport          library measurement passport + validation gate status (identifiability, calibration, gate, controls)
  evidence          multi-marker evidence per object and the combined measurement status (named states, never averaged)
  sufficiency       empirical sampling sufficiency (subsampling, families, tolerance from the parameter file)
  precision         per-unit precision: cluster-robust CI with families as clusters, individuals needed per design,
                    held-out validation (leave families out)
  formula           the formula interface over one cluster (nesting and model formulas)
  cluster-report    self-contained HTML report of one cluster from a unit table and group columns
  report            reviewer-proof default report of any estimate table (per-locus table, family spread, events,
                    control spread, dependency, confounders, depth comments)
Every command writes a run record (RUN_RECORD_<command>.json) and a provenance header in every table.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

from . import MEASURE_VERSION, controls as CT, defaults as DF
from .runrecord import Run

HERE = os.path.dirname(os.path.abspath(__file__))
PARAMS = os.path.join(HERE, "params")
EXPERIMENTAL = "[EXPERIMENTAL]"
NOT_FOR_RELEASE = "NOT FOR RELEASE (no calibration of record passed; v0.2 release policy)"


def _read(p, required=None, what="table"):
    if not p:
        if required:
            sys.exit(f"missing --{required}: {what}")
        return None
    t = pd.read_csv(p, sep="\t", comment="#")
    return t


def _need(t, cols, name):
    miss = [c for c in cols if c not in t.columns]
    if miss:
        sys.exit(f"{name}: missing column(s) {miss}; columns found: {list(t.columns)}")


def _params(name):
    with open(os.path.join(PARAMS, name), encoding="utf-8") as fh:
        return json.load(fh)


def _groups(args, samples):
    """family / group per sample from --groups (sample + family [+ group] columns); missing -> ''."""
    g = _read(getattr(args, "groups", None))
    fam = {s: "" for s in samples}
    grp = {s: "" for s in samples}
    if g is not None:
        sc = args.sample_col if args.sample_col in g.columns else g.columns[0]
        fc = args.family_col
        if fc not in g.columns:
            sys.exit(f"--groups has no family column '{fc}' (--family-col)")
        for r in g.itertuples(index=False):
            d = r._asdict()
            s = str(d[sc])
            if s in fam:
                fam[s] = "" if pd.isna(d[fc]) else str(d[fc])
                if args.group_col in d and not pd.isna(d[args.group_col]):
                    grp[s] = str(d[args.group_col])
    return fam, grp


def _common_report(run, est, args, value, target, sample, controls_tbl=None, array_targets=(), extra_name=""):
    """The rule-11 default outputs written beside every estimate table."""
    fam, _ = _groups(args, est[sample].astype(str).unique())
    e = est.copy()
    e[sample] = e[sample].astype(str)
    e["family"] = e[sample].map(fam).fillna("")
    sampling, declared = DF.sampling_statement(_read(getattr(args, "sampling", None)), e[sample], e["family"])
    conf_decl = _read(getattr(args, "confounders", None))
    cdt = _read(getattr(args, "control_depth_table", None))
    lines = DF.header_lines(sampling, conf_decl is not None) + [DF.depth_range_line(e, "control_depth")]
    run.extra = [l for l in run.extra if not l.startswith(("# sampling", "# confounders", "# control depth range", "# estimates are"))] + lines
    orth = _read(getattr(args, "orthogonal", None))
    dep = DF.dependency_classes(e, estimator="estimator" if "estimator" in e.columns else "_none", target=target,
                                declared=_read(getattr(args, "independent", None)))
    lt = DF.locus_table(e, value=value, target=target, sample=sample, family="family", controls=controls_tbl, orthogonal=orth,
                        dependency=dep, array_targets=array_targets)
    run.write(lt, f"LOCUS_TABLE{extra_name}.tsv")
    run.write(DF.family_summary(e, value=value, target=target, sample=sample), f"FAMILY_SUMMARY{extra_name}.tsv")
    run.write(DF.events(e, target=target, sample=sample), f"EVENTS_BY_FAMILY{extra_name}.tsv")
    run.write(dep, f"EVIDENCE_DEPENDENCY{extra_name}.tsv")
    conf = DF.confounder_table(e, sample=sample, control_depth_table=cdt, declared=conf_decl)
    run.write(conf, f"CONFOUNDERS_PER_INDIVIDUAL{extra_name}.tsv")
    run.write(DF.confounder_association(e, conf, value=value, target=target, sample=sample), f"CONFOUNDER_ASSOCIATION{extra_name}.tsv")
    num = [c for c in conf.columns if c in ("control_depth", "gc_bias_slope", "duplicate_rate", "insert_size")]
    run.write(DF.adjusted_estimates(e, conf, value=value, target=target, sample=sample, numeric=num, strata="family"),
              f"ESTIMATES_RAW_AND_ADJUSTED{extra_name}.tsv")
    csd = DF.control_spread(controls_tbl).get("single_copy", np.nan)
    run.write(DF.depth_comments(e, value=value, target=target, sample=sample, control_sd=csd,
                                min_control_depth=getattr(args, "min_control_depth", DF.DEFAULT_MIN_CONTROL_DEPTH)),
              f"DEPTH_COMMENTS{extra_name}.tsv")
    return lt


# ------------------------------------------------------------------------------------------------ controls
def cmd_controls(args):
    run = Run("controls", args.out, {"targets": args.targets}, dict(min_control_sets=args.min_control_sets,
                                                                     array_classes=args.array_classes), EXPERIMENTAL)
    run.write(CT.inventory(), "CONTROLS_INVENTORY.tsv")
    if args.targets:
        t = pd.read_csv(args.targets, sep="\t", comment="#", dtype=str)
        plan, errors, actions = CT.plan_default_controls(t, CT.parse_switches(args.no_control), args.min_control_sets,
                                                         tuple((args.array_classes or "").split(",")) if args.array_classes else ())
        run.extra = CT.plan_header(plan)
        run.write(plan, "CONTROL_PLAN.tsv")
        for e in errors:
            print("[error]", e)
        print(plan.to_string(index=False))
        print("default actions:", actions or "none")
    run.close()
    print(f"wrote {args.out}")


# ------------------------------------------------------------------------------------------------ identifiability (KW01)
def cmd_identifiability(args):
    from . import identifiability as I
    words = _read(args.words, "words", "word table: word, region[, outside, locus_mult, eligible, eligible_single]")
    inc = _read(args.incidence, "incidence", "incidence table: word, copy, mult")
    _need(words, ["word", "region"], "--words")
    _need(inc, ["word", "copy", "mult"], "--incidence")
    copies = list(dict.fromkeys(inc["copy"].astype(str))) if not args.copies else \
        list(pd.read_csv(args.copies, sep="\t", comment="#").iloc[:, 0].astype(str))
    wi = {w: i for i, w in enumerate(words["word"].astype(str))}
    ci = {c: i for i, c in enumerate(copies)}
    bad = set(inc["word"].astype(str)) - set(wi)
    if bad:
        sys.exit(f"--incidence names {len(bad)} word(s) absent from --words (first: {sorted(bad)[:3]})")
    W = words.copy()
    for c, dflt in (("outside", 0), ("locus_mult", np.nan), ("eligible", True)):
        if c not in W.columns:
            W[c] = dflt
    W["eligible"] = W["eligible"].astype(str).str.lower().isin(["1", "true", "yes"]) if W["eligible"].dtype == object else W["eligible"].astype(bool)
    L = pd.DataFrame(dict(word=inc["word"].astype(str).map(wi).astype(int), copy=inc["copy"].astype(str).map(ci).astype(int),
                          mult=inc["mult"].astype(int)))
    spans = {}
    if args.spans:
        s = _read(args.spans)
        _need(s, ["copy", "contig", "start0", "end"], "--spans")
        spans = {str(r.copy): (str(r.contig), int(r.start0), int(r.end)) for r in s.itertuples()}
    lm = I.LocusMarkers(args.locus, args.k, copies, W.reset_index(drop=True), L, spans, os.path.basename(args.words))
    configs = I.CONFIGS
    res = I.resolve(lm, configs)
    run = Run("identifiability", args.out, dict(words=args.words, incidence=args.incidence, spans=args.spans, sets=args.sets),
              dict(locus=args.locus, k=args.k, configs=configs, primary=I.PRIMARY_CONFIG, coordinates="spans 0-based half-open"),
              EXPERIMENTAL)
    pt = res["patterns"].copy()
    pt["units"] = pt.units.map(lambda t: ";".join(map(str, t)))
    pt["mults"] = pt.mults.map(lambda t: ";".join(map(str, t)))
    run.write(pt, "MARKER_RESOLUTION_MATRIX.tsv")
    run.write(res["summary"], "MARKER_RESOLUTION_SUMMARY.tsv")
    cl = res["classes"].copy()
    cl["primary_configuration"] = (cl.scope == I.PRIMARY_CONFIG[0]) & (cl.min_regions == I.PRIMARY_CONFIG[1])
    run.write(cl, "MARKER_EQUIVALENCE_CLASSES.tsv")
    p0 = res["patterns"]
    own = res["diag"]["own_regions"]
    run.write(I.leave_copy_out(p0, res["unit_names"], I.PRIMARY_CONFIG[1], own), "LEAVE_COPY_OUT_cross_detection.tsv",
              extra=["# C15 analogue on the pattern matrix (reference side); pass rule open (author)"])
    if args.sets:
        st = _read(args.sets)
        _need(st, ["set", "copy"], "--sets")
        sets = {k: [ci[c] for c in d["copy"].astype(str) if c in ci] for k, d in st.groupby("set")}
        run.write(I.leave_set_out(p0, res["unit_names"], sets, own), "LEAVE_SET_OUT_cross_detection.tsv",
                  extra=["# C16 / C17 analogue on the pattern matrix (reference side); pass rule open (author)"])
    s = res["summary"]
    print(s[["scope", "min_regions", "n_copies", "rank", "n_copies_COPY_DIRECT", "n_copies_GROUP_ONLY", "n_copies_NO_MARKER"]].to_string(index=False))
    run.close()
    print(f"wrote {args.out}")


# ------------------------------------------------------------------------------------------------ estimate (KW01 estimates)
def cmd_estimate(args):
    from . import estimate as E
    R = _read(args.regions, "regions", "region table: unit, sample, region, num, den [, locus, control_depth]")
    _need(R, ["unit", "sample", "region", "num", "den"], "--regions")
    if "locus" not in R.columns:
        R["locus"] = args.locus or "locus"
    R["sample"] = R["sample"].astype(str)
    rows = []
    for (loc, unit), d in R.groupby(["locus", "unit"], sort=False):
        regs = list(dict.fromkeys(d["region"]))
        samples = list(dict.fromkeys(d["sample"]))
        num = d.pivot_table(index="sample", columns="region", values="num", aggfunc="sum").reindex(index=samples, columns=regs)
        den = d.pivot_table(index="sample", columns="region", values="den", aggfunc="sum").reindex(index=samples, columns=regs)
        seeds = [E.cell_seed(args.seed, loc, unit, s, args.k, args.variant) for s in samples]
        r = E.unit_estimate(num.fillna(0).to_numpy(), den.fillna(0).to_numpy(), nb=args.nb, min_expected_obs=args.min_expected_obs,
                            cut=args.cut, presence_point=args.presence_point, min_regions=args.min_regions, cell_seeds=seeds, method=args.interval)
        pat = E.region_pattern_class(r["n_low"], r["n_mid"], r["n_high"], r["n_regions"])
        cdep = d.groupby("sample")["control_depth"].median().reindex(samples) if "control_depth" in d.columns else pd.Series(np.nan, index=samples)
        for i, s in enumerate(samples):
            st = r["state"][i]
            rows.append(dict(locus=loc, unit=unit, sample=s, n_regions=r["n_regions"], dosage=r["dosage"][i], lo=r["lo"][i], hi=r["hi"][i],
                             state=st, state_reading=E.state_reading(st, pat[i] if st != "presence" else ""),
                             region_pattern=pat[i] if st not in ("presence", "not resolvable", "insufficient coverage") else "",
                             n_regions_below_cut=r["n_low"][i], n_regions_ge_presence_point=r["n_high"][i],
                             expected_obs_at_half=r["exp_half"][i], control_depth=cdep.iloc[i],
                             raw_value=float(num.loc[s].sum()), normalisation="ratio of sums over regions: num / den (den = expected "
                             "single-copy control depth of the same words; GC-matched when the caller's den is)",
                             cell_seed=f"{args.seed}|{loc}|{unit}|{s}|{args.k}|{args.variant}"))
    out = pd.DataFrame(rows)
    run = Run("estimate", args.out, dict(regions=args.regions, groups=args.groups, sampling=args.sampling, confounders=args.confounders),
              dict(nb=args.nb, base_seed=args.seed, k=args.k, variant=args.variant, cut=args.cut, presence_point=args.presence_point,
                   min_regions=args.min_regions, min_expected_obs=args.min_expected_obs, interval=args.interval,
                   sampling_of_the_interval="unit = region; n = number of regions of the unit; rule = " + (
                       "one region left out at a time, t limits" if args.interval == "left-out" else "resampling with replacement, "
                       f"{args.nb} draws; seed = [base_seed, first 8 bytes of sha256('locus|unit|sample|k|variant')]")),
              EXPERIMENTAL)
    run.extra = ["# states: presence / low / absent / ambiguous / insufficient coverage / not resolvable; 'absent' = reference words "
                 "not observed, never a deletion call"]
    run.write(out, "UNIT_ESTIMATES.tsv")
    e2 = out.rename(columns={"dosage": "estimate", "unit": "target", "expected_obs_at_half": "expected_obs"})
    if args.interval == "left-out":
        e2["interval_regions"] = e2.n_regions
    _common_report(run, e2, args, "estimate", "target", "sample", controls_tbl=_read(args.control_estimates))
    run.close()
    print(out.state.value_counts().to_string())
    print(f"wrote {args.out}")


# ------------------------------------------------------------------------------------------------ calibrate (KW02)
def cmd_calibrate(args):
    from . import calibration as C
    ctl = _read(args.controls, "controls", "control word counts: sample, word, count, expected")
    neg = _read(args.neg, "neg", "NEG- absent word counts: sample, word, count, expected")
    arch = _read(args.architectures, "architectures", "architecture table: architecture, region, offset [, locus]")
    for t, n in ((ctl, "--controls"), (neg, "--neg")):
        _need(t, ["sample", "word", "count", "expected"], n)
    _need(arch, ["architecture", "region", "offset"], "--architectures")
    samples = sorted(set(ctl["sample"].astype(str)))
    bx = ctl.pivot_table(index="sample", columns="word", values="count", aggfunc="sum").reindex(samples)
    bd = ctl.pivot_table(index="sample", columns="word", values="expected", aggfunc="sum").reindex(samples)
    nx = neg.pivot_table(index="sample", columns="word", values="count", aggfunc="sum").reindex(samples)
    nd = neg.pivot_table(index="sample", columns="word", values="expected", aggfunc="sum").reindex(samples)
    keep = bx.notna().all(0) & bd.notna().all(0)
    keepn = nx.notna().all(0) & nd.notna().all(0)
    ctl_depth = np.nanmedian(bd.loc[:, keep].to_numpy(float), axis=1)
    pool = C.ControlPool(bx.loc[:, keep].to_numpy(), bd.loc[:, keep].to_numpy(), nx.loc[:, keepn].to_numpy(), nd.loc[:, keepn].to_numpy(),
                         ctl_depth, recentre=not args.no_recentre, control_k=args.k)
    dos = [float(x) for x in args.dosages.split(",")]
    covs = [float(x) for x in args.coverage.split(",")]
    models = args.models.split(",")
    rng = np.random.default_rng(args.seed)
    acc = C.Accumulator()
    cal = []
    for a, d in arch.groupby("architecture", sort=False):
        regs = [np.asarray(g["offset"].astype(int)) for _, g in d.groupby("region", sort=False)]
        A = C.Architecture(str(d["locus"].iloc[0]) if "locus" in d.columns else "locus", str(a), args.k, "real", regs)
        for model in models:
            for cov in covs:
                pts = []
                for dv in dos:
                    sc = C.Scenario(dosage=dv, coverage=cov, model=model)
                    try:
                        res = C.simulate(A, pool, sc, args.draws, rng, nb=args.nb, method=args.interval, min_expected_obs=args.min_expected_obs,
                                         read_len=args.read_length)
                    except ValueError as e:
                        sys.exit(f"calibrate: {e} (architecture {A.name}, dosage {dv}): give more control / NEG- words "
                                 "(--controls / --neg) or a smaller architecture; nothing was written")
                    acc.add((A.locus, A.name, C.region_bin(A.n_regions), model, cov, dv), res)
                    pts.append((dv, float(np.nanmean(res["est"]["dosage"]))))
                x, y = np.array(pts).T
                ok = np.isfinite(y)
                b = np.polyfit(x[ok], y[ok], 1) if ok.sum() >= 2 else (np.nan, np.nan)
                cal.append(dict(locus=A.locus, architecture=A.name, n_regions=A.n_regions, correlation_model=model, coverage_factor=cov,
                                calibration_slope=b[0], calibration_intercept=b[1], n_dosage_levels_in_fit=int(ok.sum())))
    grid = pd.DataFrame(acc.rows(["locus", "architecture", "n_regions_bin", "correlation_model", "coverage_factor", "true_dosage"]))
    run = Run("calibrate", args.out, dict(controls=args.controls, neg=args.neg, architectures=args.architectures),
              dict(interval=args.interval, k=args.k, read_length=args.read_length, dosages=dos, coverage=covs, models=models, draws=args.draws, nb=args.nb,
                   seed=args.seed, recentre=not args.no_recentre, min_expected_obs=args.min_expected_obs,
                   sampling="pseudo-copies: for every individual, `draws` pseudo-copies per architecture and scenario; control words "
                            "drawn without replacement from a shuffled pool (one numpy default_rng(seed) for the run); binomial thinning"),
              EXPERIMENTAL)
    run.extra = ["# calibration on the user's own control counts; these numbers are this run's calibration, not a shipped one",
                 "# limits (lane WL57 KW02): heterozygous divergence, indels, GC-dependent dropout inside divergent copies, partial "
                 "loss of an unreferenced paralogue are not simulated; m_eff ignores read-length variation and pairing"]
    run.write(grid, "MARKER_SENSITIVITY_GRID.tsv")
    run.write(pd.DataFrame(cal), "DOSAGE_CALIBRATION.tsv")
    rec = dict(kind="kweave_measure calibration", version=MEASURE_VERSION, inputs=run.inputs, parameters=run.params,
               n_individuals=len(samples), n_control_words=int(keep.sum()), n_neg_words=int(keepn.sum()))
    with open(os.path.join(args.out, "CALIBRATION_RECORD.json"), "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1, default=str)
    run.written.append("CALIBRATION_RECORD.json")
    run.close()
    print(grid[["architecture", "correlation_model", "coverage_factor", "true_dosage", "sensitivity", "false_detection", "dosage_bias"]].to_string(index=False))
    print(f"wrote {args.out}")


# ------------------------------------------------------------------------------------------------ passport (KW03 / KW07)
def cmd_passport(args):
    summ = _read(args.identifiability)
    gate = _read(args.gate)
    plan = _read(args.control_plan)
    cal = None
    if args.calibration:
        with open(args.calibration, encoding="utf-8") as fh:
            cal = json.load(fh)
    rows = []
    libs = summ if summ is not None else pd.DataFrame([dict(locus=args.library or "library", k=np.nan)])
    if summ is not None and "min_regions" in summ.columns:
        libs = summ[(summ.scope == "all_locus_confined") & (summ.min_regions == 3)]
    gate_failed, gate_nr = [], []
    if gate is not None:
        _need(gate, ["control_id", "gate_state"], "--gate")
        g = gate.drop_duplicates("control_id")
        gate_failed = sorted(g[g.gate_state.astype(str).str.startswith("FAIL")].control_id)
        gate_nr = sorted(g[g.gate_state.astype(str).isin(["NOT_RUN", "FAIL_MISSING", "FAIL_NOT_TESTED"])].control_id)
    ctl_nr = sorted(plan[plan.state == CT.NOT_RUN].control_id) if plan is not None else ["control plan not given"]
    for r in libs.itertuples():
        reasons = []
        if gate is None:
            reasons.append("no gate table")
        if gate_failed:
            reasons.append("gates failed or not run: " + ",".join(gate_failed))
        if ctl_nr:
            reasons.append("default controls not run: " + ",".join(ctl_nr))
        if cal is None:
            reasons.append("no calibration of record")
        status = "NOT FINAL: " + "; ".join(reasons) if reasons else "MEASURED (gates passed, calibration of record given)"
        rows.append(dict(library_id=f"{r.locus}.k{getattr(r, 'k', '')}", locus=r.locus, k=getattr(r, "k", np.nan),
                         n_copies=getattr(r, "n_copies", np.nan), rank=getattr(r, "rank", np.nan),
                         n_copies_COPY_DIRECT=getattr(r, "n_copies_COPY_DIRECT", np.nan),
                         n_copies_GROUP_ONLY=getattr(r, "n_copies_GROUP_ONLY", np.nan),
                         n_copies_NO_MARKER=getattr(r, "n_copies_NO_MARKER", np.nan),
                         gates_failed=",".join(gate_failed), gates_not_run=",".join(gate_nr),
                         default_controls_not_run=",".join(ctl_nr),
                         calibration=(f"record {os.path.basename(args.calibration)}" if cal else "none"),
                         release_state=("released for dosage" if not reasons else NOT_FOR_RELEASE if cal is None else "withheld (gates / controls)"),
                         estimate_status=status, unit="copy equivalents relative to the reference (not copy number)"))
    run = Run("passport", args.out, dict(identifiability=args.identifiability, gate=args.gate, control_plan=args.control_plan,
                                         calibration=args.calibration), {}, EXPERIMENTAL)
    run.write(pd.DataFrame(rows), "LIBRARY_MEASUREMENT_PASSPORT.tsv")
    if gate is not None:
        gs = gate.copy()
        gs["resolved"] = gs.gate_state.astype(str).isin(["PASS", "PASS_REPORTED", "ALLOWED_NOT_TESTED"])
        run.write(gs, "VALIDATION_GATE_STATUS.tsv", extra=["# a gate is resolved only when its own pass rule is met on real reads"])
    run.close()
    print(pd.DataFrame(rows)[["library_id", "estimate_status"]].to_string(index=False))


# ------------------------------------------------------------------------------------------------ evidence (WL58 A)
def cmd_evidence(args):
    from . import evidence as EV
    meas = _read(args.measurements, "measurements", "long table: object_id, channel, sample, dosage, lo, hi, state, n_regions, n_words")
    ch = _read(args.channels, "channels", "channel table: channel, estimator_family, dependence_block, block_label, block_primary, has_state")
    meas = meas.rename(columns={args.sample_col: "fish_id"})
    for c, d in (("benchmark", args.set_name), ("level", "unit")):
        if c not in meas.columns:
            meas[c] = d
    if "benchmark" not in ch.columns:
        ch["benchmark"] = args.set_name
    for c in ("shares_reads_with", "shares_words_with", "source"):
        if c not in ch.columns:
            ch[c] = ""
    ev = EV.multi_marker_evidence(meas, ch, cuts=(args.cut_low, args.cut_high), min_regions=args.min_regions)
    cs = EV.combined_status(ev)
    run = Run("evidence", args.out, dict(measurements=args.measurements, channels=args.channels),
              dict(cuts=(args.cut_low, args.cut_high), min_regions=args.min_regions), EXPERIMENTAL)
    run.extra = ["# channels of one dependence block count as ONE piece of evidence; channels of different blocks read from the "
                 "same library still share reads (see EVIDENCE_DEPENDENCY)"]
    run.write(ev.rename(columns={"fish_id": args.sample_col}), "MULTI_MARKER_EVIDENCE.tsv")
    run.write(cs.rename(columns={"fish_id": args.sample_col}), "COMBINED_MEASUREMENT_STATUS.tsv")
    run.write(EV.channel_correlation(meas, min_fish=args.min_fish).rename(columns={"fish_id": args.sample_col}), "CHANNEL_CORRELATION.tsv")
    dep = ch[["channel", "dependence_block", "shares_reads_with", "shares_words_with"]].copy()
    dep["dependency_class"] = np.where(dep.duplicated("dependence_block", keep=False), "same block (one piece of evidence)",
                                       "own block; shares reads with the other channels of the library (not independent)")
    run.write(dep, "EVIDENCE_DEPENDENCY.tsv")
    run.close()
    print(cs.combined_status.value_counts().to_string())


# ------------------------------------------------------------------------------------------------ sufficiency / precision (WL58 B3.3, W1)
def _matrix(args):
    v = _read(args.values, "values", "long table: sample, object, value")
    _need(v, [args.sample_col, args.object_col, args.value_col], "--values")
    v[args.sample_col] = v[args.sample_col].astype(str)
    X = v.pivot_table(index=args.sample_col, columns=args.object_col, values=args.value_col, aggfunc="mean")
    fam, _ = _groups(args, X.index)
    if not any(fam.values()):
        sys.exit("--groups with a family column is needed: individuals of one family are not independent draws")
    fams = pd.Series([fam[s] or f"__single_{s}" for s in X.index], index=X.index)
    fam_rows = [np.flatnonzero((fams == f).to_numpy()) for f in dict.fromkeys(fams)]
    return v, X, fam_rows, fams


def cmd_sufficiency(args):
    from . import empirical as EM
    v, X, fam_rows, fams = _matrix(args)
    Xa = X.to_numpy(float)
    ok_cols = np.isfinite(Xa).all(0)
    Xa, objs = Xa[:, ok_cols], list(X.columns[ok_cols])
    cfg = _params("FROZEN_VALIDATION_DEFINITIONS_WL58_phaseB33.json")["sufficiency"]
    N = Xa.shape[0]
    g = EM.grid(N, args.step)
    rng = np.random.default_rng(args.seed)
    full = Xa.mean(0)
    tol = EM.tol_value(full, cfg)
    rows = []
    for design in ("D1_random", "D2_family_balanced"):
        draws = (lambda n, R: EM.draw_random(rng, N, n, R)) if design == "D1_random" else (lambda n, R: EM.draw_balanced(rng, fam_rows, n, R))
        vals = EM.curve(lambda idx: EM.est_mean(Xa, idx), N, g, draws, args.draws)
        steps, concl = EM.judge(vals, full, tol, g, share_min=cfg.get("share_of_resamples_min", 0.95), k=args.k)
        for o, c in zip(objs, concl):
            rows.append(dict(object=o, design=design, n_individuals=N, n_families=len(fam_rows), full_sample_mean=full[objs.index(o)],
                             tolerance=tol[objs.index(o)], **c))
    out = pd.DataFrame(rows)
    run = Run("sufficiency", args.out, dict(values=args.values, groups=args.groups, sampling=args.sampling),
              dict(step=args.step, draws=args.draws, seed=args.seed, k=args.k, tolerance_rule=cfg.get("mean_change_rel_tolerance"),
                   sampling="subsamples of n individuals without replacement (D1) and evenly across families (D2); "
                            f"{args.draws} draws per grid step; numpy default_rng({args.seed}); grid {g}"), EXPERIMENTAL)
    s, _ = DF.sampling_statement(_read(args.sampling), X.index, fams)
    run.extra = [f"# sampling: {s}", "# individuals of one family are not independent: D2 shows the family structure; "
                 "a stable run near N is partly by construction (nestedness, reported)",
                 f"# objects not assessed (a missing value in some individual): {int((~ok_cols).sum())} of {len(ok_cols)}"]
    run.write(out, "SAMPLING_SUFFICIENCY_EMPIRICAL.tsv")
    run.close()
    print(out.groupby(["design", "status"]).size().to_string())


def cmd_precision(args):
    from . import w1 as W1, w11 as W11
    v, X, fam_rows, fams = _matrix(args)
    Xa = X.to_numpy(float)
    ok = np.isfinite(Xa).all(0)
    Xa, objs = Xa[:, ok], list(X.columns[ok])
    cfg = _params("FROZEN_VALIDATION_DEFINITIONS_WL58_phaseW0_W1.json")
    wcfg = cfg.get("W1", {}) if isinstance(cfg.get("W1"), dict) else {}
    tcfg = dict(low_dosage_cut=0.25, ci_halfwidth_rel_target=args.rel_target, ci_halfwidth_abs_target_low_dosage=args.abs_target)
    cm = W1.cluster_mean(Xa, fam_rows)
    vc = W1.components(Xa, fam_rows)
    eps = W1.eps_target(cm["mean"], tcfg)
    fam_sizes = [len(r) for r in fam_rows]
    need = W11.fish_needed_t(vc, cm["S"], eps, fam_sizes)
    rng = np.random.default_rng(args.seed)
    parts, exhaustive = W1.parts_leave_families_out(fam_rows, rng, args.partitions)
    ho = W1.heldout(Xa, parts, eps)
    rows = []
    for j, o in enumerate(objs):
        r = dict(object=o, n_individuals=Xa.shape[0], n_families=len(fam_rows), mean=cm["mean"][j], se_cluster_robust=cm["se"][j],
                 ci_halfwidth_t=cm["halfwidth"][j], sd_between_individuals=cm["S"][j], n_effective=cm["n_eff"][j],
                 icc_family=vc["icc"][j], design_effect_model=vc["deff_model"][j], halfwidth_target=eps[j],
                 heldout_coverage_leave_families_out=ho["coverage"][j], heldout_agreement=ho["agreement"][j],
                 n_partitions=ho["n_partitions"], partitions_exhaustive=bool(exhaustive))
        for d, a in need.items():
            r[f"individuals_needed__{d}"] = a[j] if np.ndim(a) else a
        rows.append(r)
    run = Run("precision", args.out, dict(values=args.values, groups=args.groups, sampling=args.sampling),
              dict(rel_target=args.rel_target, abs_target=args.abs_target, seed=args.seed, partitions=args.partitions,
                   sampling="leave-families-out partitions of the families (exhaustive when few), numpy default_rng(seed)"), EXPERIMENTAL)
    s, _ = DF.sampling_statement(_read(args.sampling), X.index, fams)
    run.extra = [f"# sampling: {s}", "# families are clusters (CR1 standard error, t with families - 1 df); individuals needed "
                 "per design are projections (model), not observations"]
    run.write(pd.DataFrame(rows), "PER_UNIT_PRECISION.tsv")
    run.close()
    print(f"{len(rows)} objects; wrote {args.out}")


# ------------------------------------------------------------------------------------------------ formula / cluster report (WL58 W3)
def _cluster_graph(args):
    from . import formula as FO
    units = _read(args.units, "units", "unit table: copy (unit id) + one column per layer (e.g. OG, tree_group)")
    _need(units, [args.unit_col], "--units")
    d = _read(args.dosage, "dosage", "long table: sample, unit, dosage")
    _need(d, [args.sample_col, args.unit_col, args.value_col], "--dosage")
    d[args.sample_col] = d[args.sample_col].astype(str)
    X = d.pivot_table(index=args.sample_col, columns=args.unit_col, values=args.value_col, aggfunc="mean")
    ids = [u for u in units[args.unit_col].astype(str) if u in set(map(str, X.columns))]
    X.columns = X.columns.astype(str)
    X = X[ids]
    fam, grp = _groups(args, X.index)
    layers = []
    U = units.set_index(units[args.unit_col].astype(str)).loc[ids]
    for lev, col in (("OG", args.og_col), ("tree_group", args.tree_group_col), ("domain_type", args.domain_col),
                     ("architecture", args.architecture_col), ("feature_bin", args.feature_bin_col)):
        if col and col in U.columns:
            items = sorted(set(x for v in U[col].dropna().astype(str) for x in v.split(";") if x))
            M = np.array([[it in str(v).split(";") for it in items] for v in U[col].fillna("")], bool)
            layers.append((FO.OBJECT[lev], M, items))
    layers.append((FO.OBJECT["copy"], np.eye(len(ids), dtype=bool), ids))
    g = FO.ClusterGraph(args.cluster, X.to_numpy(float), np.array(X.index), np.array([fam[s] for s in X.index]),
                        np.array([grp[s] for s in X.index]), layers)
    return g, X, fam, grp


def cmd_formula(args):
    from . import formula as FO
    g, X, fam, grp = _cluster_graph(args)
    try:
        res = FO.evaluate(args.formula, g)
    except FO.FormulaError as e:
        sys.exit(f"formula: {e}")
    run = Run("formula", args.out, dict(units=args.units, dosage=args.dosage, groups=args.groups), dict(formula=args.formula,
                                                                                                         cluster=args.cluster), EXPERIMENTAL)
    s, _ = DF.sampling_statement(_read(args.sampling), X.index, list(fam.values()))
    run.extra = [f"# sampling: {s}", f"# formula: {args.formula}", "# item dosage = sum of member units (copy equivalents)"]
    run.write(res, "FORMULA_RESULT.tsv")
    run.close()
    print(res.head(30).to_string(index=False))


def cmd_cluster_report(args):
    from . import htmlreport as H, formula as FO
    g, X, fam, grp = _cluster_graph(args)
    est = X.stack().rename("estimate").reset_index()
    est.columns = ["sample", "target", "estimate"]
    run = Run("cluster-report", args.out, dict(units=args.units, dosage=args.dosage, groups=args.groups, sampling=args.sampling,
                                              confounders=args.confounders), dict(cluster=args.cluster), EXPERIMENTAL)
    lt = _common_report(run, est, args, "estimate", "target", "sample", controls_tbl=_read(args.control_estimates))
    groups = sorted(set(v for v in grp.values() if v))
    blocks = [H.block("Per-unit table", H.table(lt.round(4), "lt", rowid="target"), ["LOCUS_TABLE.tsv"],
                      note="n individuals, n families, among-individual SD beside the control SD; orthogonal check as declared")]
    nest = FO.evaluate("~ cluster / family / copy", g) if any(fam.values()) else FO.evaluate("~ cluster / copy", g)
    blocks.append(H.block("Dosage by family and unit", H.table(nest.round(4), "nest"), ["FORMULA nesting"], formula=nest.attrs.get("formula")))
    if groups:
        part = FO.evaluate("dosage@copy ~ group + family", g)
        blocks.append(H.block("Share of variance: group then family", H.table(part.round(4), "part"), ["FORMULA model"],
                              formula=part.attrs.get("formula"), note="sums of squares are sequential; no p value"))
    vals = X.to_numpy(float)
    vmax = np.nanmax(vals) if np.isfinite(vals).any() else 1.0
    svg = H.svg_matrix(f"{args.cluster}: dosage per individual and unit", "copy equivalents relative to the reference",
                       [f"{s} ({fam[s] or 'family not declared'})" for s in X.index], list(X.columns), vals / (vmax or 1.0),
                       [[H.num(x, 2) for x in row] for row in vals])
    blocks.insert(0, H.figure(svg, "mat", caption="Missing values are hatched (not assessed), never 0."))
    s, _ = DF.sampling_statement(_read(args.sampling), X.index, list(fam.values()))
    pg = H.page("main", args.cluster, f"[EXPERIMENTAL] sampling: {s}", ["copy number (estimates are copy equivalents)"], blocks)
    html = H.document(f"{args.cluster} cluster report", f"kweave_measure {MEASURE_VERSION}; {s}", [("main", "Cluster")], groups, pg)
    with open(os.path.join(args.out, f"CLUSTER_REPORT_{args.cluster}.html"), "w", encoding="utf-8") as fh:
        fh.write(html)
    run.written.append(f"CLUSTER_REPORT_{args.cluster}.html")
    run.close()
    print(f"wrote {args.out}")


# ------------------------------------------------------------------------------------------------ report (rule 11 on any table)
def cmd_report(args):
    est = _read(args.estimates, "estimates", "estimate table: sample, target, estimate [, estimator, state, control_depth, lo, hi]")
    ren = {args.sample_col: "sample", args.target_col: "target", args.value_col: "estimate"}
    if "control_depth" not in est.columns and "control_depth_global" in est.columns:
        ren["control_depth_global"] = "control_depth"
    est = est.rename(columns=ren)
    _need(est, ["sample", "target", "estimate"], "--estimates")
    if args.policy and "policy" in est.columns:
        est = est[est.policy.astype(str) == args.policy]
    if args.level and "level" in est.columns:
        est = est[est.level.astype(str) == args.level]
    ctl = _read(args.control_estimates)
    if ctl is None and "level" in est.columns:
        hold = est[est.level.astype(str) == "control"]
        if len(hold):
            ctl = hold.assign(control_kind="single_copy")
        est = est[est.level.astype(str) != "control"]
    if "status" in est.columns and "state" not in est.columns:
        est["state"] = est["status"]
    if "normalisation" not in est.columns:
        est["normalisation"] = args.normalisation
    arr = set((args.array_targets or "").split(",")) - {""}
    run = Run("report", args.out, dict(estimates=args.estimates, groups=args.groups, sampling=args.sampling, confounders=args.confounders,
                                       orthogonal=args.orthogonal, control_estimates=args.control_estimates),
              dict(min_control_depth=args.min_control_depth, policy=args.policy, level=args.level), EXPERIMENTAL)
    if args.normalisation_off:
        run.extra.append(f"# normalisation switched off: {args.normalisation_off}; maturity [EXPERIMENTAL]")
    _common_report(run, est, args, "estimate", "target", "sample", controls_tbl=ctl, array_targets=tuple(arr))
    if args.marker_counts:
        mc = _read(args.marker_counts)
        if {"multiplicity", "count", "expected"} <= set(mc.columns):
            run.write(DF.saturation_check(mc.rename(columns={args.sample_col: "sample", args.target_col: "target"})), "SATURATION_C24.tsv")
    if args.specific_level and args.shared_level:
        e0 = _read(args.estimates).rename(columns={args.sample_col: "sample", args.value_col: "estimate"})
        mm = None
        if args.member_map:
            m = _read(args.member_map)
            mm = dict(zip(m.iloc[:, 0].astype(str), m.iloc[:, 1].astype(str)))
        run.write(DF.reference_bias_table(e0, args.specific_level, args.shared_level, member_map=mm), "REFERENCE_BIAS_specific_vs_shared.tsv")
    run.close()
    print(f"wrote {args.out}")


# ------------------------------------------------------------------------------------------------ parser
def _report_args(p):
    p.add_argument("--groups", help="table sample, family [, group]: family of each individual (declared, never inferred)")
    p.add_argument("--sample-col", dest="sample_col", default="sample")
    p.add_argument("--family-col", dest="family_col", default="family")
    p.add_argument("--group-col", dest="group_col", default="group")
    p.add_argument("--sampling", help="sampling table (key, value): unit, n, n_families, selection_rule[, seed]; absent -> 'sampling not declared'")
    p.add_argument("--confounders", help="declared confounders per individual (sample + columns: family, population, sex, batch, run, age ...)")
    p.add_argument("--control-depth-table", dest="control_depth_table", help="nkmer control_depth.tsv (GC bias of each library)")
    p.add_argument("--orthogonal", help="table target, orthogonal_check (e.g. 'yes: long reads'); absent -> 'not declared'")
    p.add_argument("--independent", help="table target, estimator, independent_basis (estimators from another assay)")
    p.add_argument("--control-estimates", dest="control_estimates", help="control estimates: sample, control_kind (single_copy / multi_copy), estimate")
    p.add_argument("--min-control-depth", dest="min_control_depth", type=float, default=DF.DEFAULT_MIN_CONTROL_DEPTH)


def build_parser():
    ap = argparse.ArgumentParser(prog="nkmer_cli.py measure", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mcmd", required=True)
    p = sub.add_parser("controls", help="default controls: inventory and the plan for a target table")
    p.add_argument("--targets")
    p.add_argument("--no-control", dest="no_control", action="append", help="<id>=<reason>")
    p.add_argument("--min-control-sets", dest="min_control_sets", type=int, default=2)
    p.add_argument("--array-classes", dest="array_classes")
    p.add_argument("--out", required=True)
    p = sub.add_parser("identifiability", help="marker multiplicity matrix and identifiability (KW01; reference side)")
    p.add_argument("--words", required=True); p.add_argument("--incidence", required=True); p.add_argument("--spans")
    p.add_argument("--copies", help="ordered copy ids (one column); default: order of first appearance in --incidence")
    p.add_argument("--sets", help="table set, copy for leave-set-out (C16 / C17)")
    p.add_argument("--locus", required=True); p.add_argument("--k", type=int, required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("estimate", help="unit dosage, keyed per-cell region bootstrap, states (KW01 estimates)")
    p.add_argument("--regions", required=True); p.add_argument("--locus"); p.add_argument("--k", type=int, default=31)
    p.add_argument("--interval", choices=("left-out", "resample"), default="left-out", help="left-out: one region left out at a time, "
                   "t limits; resample: regions drawn again (earlier rule, too narrow under about 20 regions)")
    p.add_argument("--variant", default="copy_level"); p.add_argument("--nb", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20261206); p.add_argument("--cut", type=float, default=0.25)
    p.add_argument("--presence-point", dest="presence_point", type=float, default=0.75)
    p.add_argument("--min-regions", dest="min_regions", type=int, default=3)
    p.add_argument("--min-expected-obs", dest="min_expected_obs", type=float, default=30.0)
    _report_args(p); p.add_argument("--out", required=True)
    p = sub.add_parser("calibrate", help="sensitivity grid and calibration on your own control counts (KW02)")
    p.add_argument("--controls", required=True); p.add_argument("--neg", required=True); p.add_argument("--architectures", required=True)
    p.add_argument("--k", type=int, default=31); p.add_argument("--read-length", dest="read_length", type=int, default=134)
    p.add_argument("--dosages", default="0,0.25,0.5,0.75,1,1.5,2"); p.add_argument("--coverage", default="1,0.5")
    p.add_argument("--models", default="CORR_BLOCK,INDEP_WORDS"); p.add_argument("--draws", type=int, default=20)
    p.add_argument("--interval", choices=("left-out", "resample"), default="left-out", help="left-out: one region left out at a time, "
                   "t limits; resample: regions drawn again (earlier rule, too narrow under about 20 regions)")
    p.add_argument("--nb", type=int, default=200); p.add_argument("--seed", type=int, default=20261206)
    p.add_argument("--min-expected-obs", dest="min_expected_obs", type=float, default=30.0)
    p.add_argument("--no-recentre", dest="no_recentre", action="store_true"); p.add_argument("--out", required=True)
    p = sub.add_parser("passport", help="library measurement passport and validation gate status")
    p.add_argument("--identifiability", help="MARKER_RESOLUTION_SUMMARY.tsv"); p.add_argument("--gate", help="gate table of nkmer gate")
    p.add_argument("--control-plan", dest="control_plan", help="CONTROL_PLAN.tsv of `measure controls`")
    p.add_argument("--calibration", help="CALIBRATION_RECORD.json of `measure calibrate`"); p.add_argument("--library")
    p.add_argument("--out", required=True)
    p = sub.add_parser("evidence", help="multi-marker evidence and combined measurement status")
    p.add_argument("--measurements", required=True); p.add_argument("--channels", required=True)
    p.add_argument("--sample-col", dest="sample_col", default="sample"); p.add_argument("--set-name", dest="set_name", default="set")
    p.add_argument("--cut-low", dest="cut_low", type=float, default=0.25); p.add_argument("--cut-high", dest="cut_high", type=float, default=0.75)
    p.add_argument("--min-regions", dest="min_regions", type=int, default=3); p.add_argument("--min-fish", dest="min_fish", type=int, default=8)
    p.add_argument("--out", required=True)
    for name in ("sufficiency", "precision"):
        p = sub.add_parser(name, help="empirical sampling sufficiency" if name == "sufficiency" else "per-unit precision and individuals needed")
        p.add_argument("--values", required=True); p.add_argument("--object-col", dest="object_col", default="object")
        p.add_argument("--value-col", dest="value_col", default="value"); p.add_argument("--seed", type=int, default=20261207)
        _report_args(p); p.add_argument("--out", required=True)
        if name == "sufficiency":
            p.add_argument("--step", type=int, default=5); p.add_argument("--draws", type=int, default=200); p.add_argument("--k", type=int, default=3)
        else:
            p.add_argument("--rel-target", dest="rel_target", type=float, default=0.10)
            p.add_argument("--abs-target", dest="abs_target", type=float, default=0.025)
            p.add_argument("--partitions", type=int, default=200)
    for name in ("formula", "cluster-report"):
        p = sub.add_parser(name, help="formula interface over one cluster" if name == "formula" else "self-contained HTML report of one cluster")
        p.add_argument("--units", required=True); p.add_argument("--dosage", required=True); p.add_argument("--cluster", required=True)
        p.add_argument("--unit-col", dest="unit_col", default="unit"); p.add_argument("--value-col", dest="value_col", default="dosage")
        for c in ("og", "tree_group", "domain", "architecture", "feature_bin"):
            p.add_argument(f"--{c.replace('_', '-')}-col", dest=f"{c}_col", help=f"column of the unit table holding the {c} layer (';'-separated items)")
        _report_args(p); p.add_argument("--out", required=True)
        if name == "formula":
            p.add_argument("--formula", required=True)
    p = sub.add_parser("report", help="reviewer-proof default report of an estimate table")
    p.add_argument("--estimates", required=True); p.add_argument("--target-col", dest="target_col", default="target")
    p.add_argument("--value-col", dest="value_col", default="estimate"); p.add_argument("--policy"); p.add_argument("--level")
    p.add_argument("--normalisation", default="GC-matched single-copy controls (nkmer dosage default)")
    p.add_argument("--normalisation-off", dest="normalisation_off", help="reason, when the estimates were made without the default normalisation")
    p.add_argument("--array-targets", dest="array_targets", help="comma list of tandem / array targets (multi-copy control SD)")
    p.add_argument("--marker-counts", dest="marker_counts", help="word table sample, target, multiplicity, count, expected (C24)")
    p.add_argument("--specific-level", dest="specific_level"); p.add_argument("--shared-level", dest="shared_level")
    p.add_argument("--member-map", dest="member_map", help="table copy group, cluster group (reference-bias table)")
    _report_args(p); p.add_argument("--out", required=True)
    from . import ports
    ports.add_parsers(sub, _report_args)
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    from . import ports
    table = {"controls": cmd_controls, "identifiability": cmd_identifiability, "estimate": cmd_estimate, "calibrate": cmd_calibrate,
             "passport": cmd_passport, "evidence": cmd_evidence, "sufficiency": cmd_sufficiency, "precision": cmd_precision,
             "formula": cmd_formula, "cluster-report": cmd_cluster_report, "report": cmd_report}
    table.update(ports.COMMANDS)
    print(f"[maturity] measure {args.mcmd}: {EXPERIMENTAL} (kweave_measure {MEASURE_VERSION}; ported WL142 MS25)")
    os.makedirs(getattr(args, "out", None) or ".", exist_ok=True)
    table[args.mcmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
