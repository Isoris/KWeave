"""Reviewer-proof defaults of every KWeave summary over individuals (WL142 PORT_RULES rule 11; acceptance rows of the
MS2 reviewer findings MS2-I18, R17-F014, R01-F010, R07-F005). They are default outputs, not options to remember.

    sampling_statement      unit, n, families / groups, selection rule from a declared sampling table, else the label
                            'sampling not declared'
    family_summary          spread among individuals also by family (family medians); a state shared by sibs is counted
                            as events (families), not individuals
    locus_table             one row per target: n fish, n families, among-fish SD, among-family SD, control SD at
                            GC-matched controls (single-copy; multi-copy for tandem targets), orthogonal check (declared
                            column, 'not declared' when absent), evidence dependency of the estimators, depth range
    dependency_classes      estimators that read the same reads are 'shared reads (not independent)'
    confounders             computed per individual (control depth, GC bias of the library from the control depth by GC
                            class, duplicate rate and insert size when the read source gives them) plus the declared ones;
                            association of every target with each, and the estimate raw and adjusted side by side
    depth_comments          per individual x target: normalisation named, raw beside normalised, control depth, the
                            testability rule (control depth < minimum -> NOT_TESTABLE for low values, never 0),
                            expected precision at that depth, inside / outside the control spread, and whether the result
                            would hold at the lowest depth of the cohort (precision model, stated)
    saturation_check        C24: dosage from words of low and high genome multiplicity side by side (ceiling effects)
    reference_bias_table    copy-specific words against words shared by all copies, reported apart
    scope_label             two haplotypes of one individual unless a cohort or a second assembly is declared
A control variable is not a null model: no p value is produced here; where a command tests something it states its
null and opportunity denominator apart from the adjustment.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SAMPLING_NOT_DECLARED = "sampling not declared"
CONFOUNDERS_NOT_DECLARED = "confounders not declared"
NOT_DECLARED = "not declared"
DEFAULT_MIN_CONTROL_DEPTH = 5.0       # nkmer Settings.min_control_depth (proposal of record)
LOW_CUT = 0.25                        # WL57 state cut (copy equivalents relative to the reference)


# ------------------------------------------------------------------------------------------------ sampling
def read_table(path):
    if not path:
        return None
    return pd.read_csv(path, sep="\t", comment="#", dtype=str)


def sampling_statement(sampling: pd.DataFrame | None, samples=None, families=None):
    """Sampling table: key / value rows (columns key, value) with at least unit, selection_rule; n and families are
    counted from the data when not given. Returns (statement, declared bool)."""
    n = len(set(samples)) if samples is not None else None
    nf = len(set(f for f in families if isinstance(f, str) and f)) if families is not None else None
    if sampling is None or not len(sampling):
        return f"{SAMPLING_NOT_DECLARED} (n = {n} individuals in the table" + (f", {nf} families" if nf else "") + ")", False
    kv = dict(zip(sampling.iloc[:, 0].astype(str), sampling.iloc[:, 1].astype(str)))
    unit = kv.get("unit", "individual")
    rule = kv.get("selection_rule", "")
    if not rule:
        return f"{SAMPLING_NOT_DECLARED} (sampling table has no selection_rule; n = {n})", False
    parts = [f"unit {unit}", f"n {kv.get('n', n)}"]
    if nf or kv.get("n_families"):
        parts.append(f"families {kv.get('n_families', nf)}")
    if kv.get("groups"):
        parts.append(f"groups {kv['groups']}")
    parts.append(f"selection rule: {rule}")
    if kv.get("seed"):
        parts.append(f"seed {kv['seed']}")
    return "; ".join(parts), True


def scope_label(n_individuals_with_genomes=1, cohort_declared=False, second_assembly=False):
    """Scope of a comparison of two haplotypes / assemblies (rule 11)."""
    if cohort_declared:
        return "supported by a declared cohort"
    if second_assembly:
        return "two assemblies (declared)"
    return "two haplotypes of one individual" if n_individuals_with_genomes <= 1 else f"{n_individuals_with_genomes} individuals"


# ------------------------------------------------------------------------------------------------ family / events
def family_summary(est, value="estimate", target="target", sample="sample", family="family"):
    """Per target x family: n individuals, median, min, max; families without a label are 'not declared'."""
    e = est.copy()
    e[family] = e[family].fillna(NOT_DECLARED).replace("", NOT_DECLARED)
    g = e.groupby([target, family])[value]
    out = g.agg(n_individuals="count", family_median="median", family_min="min", family_max="max").reset_index()
    return out


def events(est, state="state", states=("NOT_FOUND", "absent", "LOW_SIGNAL", "low"), target="target", sample="sample",
           family="family"):
    """A state shared by sibs counts once per family: per target x state, individuals and events (families)."""
    if state not in est.columns:
        return pd.DataFrame(columns=[target, state, "n_individuals", "n_events_families", "families"])
    e = est[est[state].isin(states)].copy()
    e[family] = e[family].fillna(NOT_DECLARED).replace("", NOT_DECLARED)
    rows = []
    for (t, s), d in e.groupby([target, state]):
        fams = sorted(d[family].unique())
        n_ev = sum(1 for f in fams if f != NOT_DECLARED) + int((d[family] == NOT_DECLARED).sum())
        rows.append({target: t, state: s, "n_individuals": d[sample].nunique(), "n_events_families": n_ev,
                     "families": ";".join(fams),
                     "event_rule": "individuals of one declared family = one event; individuals without a family = one event each"})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ dependency
def dependency_classes(est, estimator="estimator", target="target", declared=None):
    """Per target: estimators present and their dependency class. Estimators computed from the same read set share
    reads: 'shared reads (not independent)'. A declared table (target, estimator, independent_basis) can name an
    estimator from another assay ('independent: <basis>')."""
    rows = []
    dec = {}
    if declared is not None and len(declared):
        for r in declared.itertuples():
            dec[(str(r.target), str(r.estimator))] = str(r.independent_basis)
    for t, d in est.groupby(target):
        ests = sorted(d[estimator].astype(str).unique()) if estimator in d.columns else ["(one)"]
        indep = [e for e in ests if (str(t), e) in dec]
        shared = [e for e in ests if e not in indep]
        cls = ("single estimator" if len(ests) == 1 else
               "shared reads (not independent)" if not indep else "partly independent")
        rows.append({target: t, "estimators": ";".join(ests), "dependency_class": cls,
                     "estimators_sharing_reads": ";".join(shared) if len(shared) > 1 else "",
                     "independent_estimators": ";".join(f"{e} ({dec[(str(t), e)]})" for e in indep)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ confounders
def gc_bias_per_sample(control_depth: pd.DataFrame, sample="sample", gc="gc_count", depth="depth_used", n="n_controls"):
    """GC bias of the library: slope of log2(control depth / median) against the GC count of the control words
    (weighted by the controls per class). nkmer dosage writes control_depth.tsv with these columns."""
    rows = []
    for s, d in control_depth.groupby(sample):
        d = d[np.isfinite(d[depth].astype(float)) & (d[depth].astype(float) > 0)]
        if len(d) < 3:
            rows.append({sample: s, "gc_bias_slope": np.nan, "gc_bias_note": "fewer than 3 GC classes with depth"})
            continue
        y = np.log2(d[depth].astype(float) / np.median(d[depth].astype(float)))
        x = d[gc].astype(float)
        w = d[n].astype(float) if n in d.columns else np.ones(len(d))
        X = np.c_[np.ones(len(x)), x]
        W = np.diag(w)
        b = np.linalg.lstsq(X.T @ W @ X, X.T @ W @ y, rcond=None)[0]
        rows.append({sample: s, "gc_bias_slope": float(b[1]), "gc_bias_note": "log2 depth per GC base of the word"})
    return pd.DataFrame(rows)


def confounder_table(est, sample="sample", control_depth_col="control_depth", control_depth_table=None, declared=None):
    """Per individual: computed confounders (control depth, GC bias) + the declared ones (any column of `declared`,
    keyed by sample). Columns that cannot be computed from the inputs are absent, not 0."""
    s = pd.DataFrame({sample: sorted(est[sample].astype(str).unique())})
    if control_depth_col in est.columns:
        cd = est.groupby(sample)[control_depth_col].median().rename("control_depth").reset_index()
        cd[sample] = cd[sample].astype(str)
        s = s.merge(cd, on=sample, how="left")
    if control_depth_table is not None and len(control_depth_table):
        g = gc_bias_per_sample(control_depth_table, sample=sample)
        g[sample] = g[sample].astype(str)
        s = s.merge(g, on=sample, how="left")
    if declared is not None and len(declared):
        dcl = declared.copy()
        key = sample if sample in dcl.columns else dcl.columns[0]
        dcl = dcl.rename(columns={key: sample})
        dcl[sample] = dcl[sample].astype(str)
        s = s.merge(dcl, on=sample, how="left", suffixes=("", "_declared"))
    return s


def _is_numeric(v):
    x = pd.to_numeric(v, errors="coerce")
    return x.notna().sum() >= max(3, int(0.8 * v.notna().sum())), x


def confounder_association(est, conf, value="estimate", target="target", sample="sample", skip=("gc_bias_note",)):
    """Per target x confounder: numeric -> Spearman rho (n); categorical -> share of variance between levels (eta
    squared, n levels). Descriptive association only: no p value, not a null model."""
    m = est[[sample, target, value]].copy()
    m[sample] = m[sample].astype(str)
    m = m.merge(conf, on=sample, how="left")
    rows = []
    for c in conf.columns:
        if c == sample or c in skip:
            continue
        for t, d in m.groupby(target):
            v = pd.to_numeric(d[value], errors="coerce")
            ok = v.notna() & d[c].notna()
            if ok.sum() < 3:
                rows.append({target: t, "confounder": c, "kind": "", "n": int(ok.sum()), "association": np.nan,
                             "measure": "fewer than 3 individuals with both values"})
                continue
            num, x = _is_numeric(d[c])
            if num:
                rho = pd.Series(v[ok]).rank().corr(pd.Series(x[ok]).rank())
                rows.append({target: t, "confounder": c, "kind": "numeric", "n": int(ok.sum()), "association": rho,
                             "measure": "Spearman rho"})
            else:
                dd = pd.DataFrame(dict(v=v[ok], g=d[c][ok].astype(str)))
                tot = ((dd.v - dd.v.mean()) ** 2).sum()
                betw = dd.groupby("g").v.apply(lambda s: len(s) * (s.mean() - dd.v.mean()) ** 2).sum()
                rows.append({target: t, "confounder": c, "kind": "categorical", "n": int(ok.sum()),
                             "association": betw / tot if tot > 0 else np.nan,
                             "measure": f"eta squared over {dd.g.nunique()} levels"})
    return pd.DataFrame(rows)


def adjusted_estimates(est, conf, value="estimate", target="target", sample="sample", numeric=None, strata=None):
    """Raw and adjusted side by side: per target, the estimate minus the linear effect of the numeric confounders
    (centred, least squares over individuals), and the stratum (e.g. family) median beside it. The raw value is kept."""
    m = est.copy()
    m[sample] = m[sample].astype(str)
    m = m.merge(conf, on=sample, how="left", suffixes=("", "_conf"))
    numeric = [c for c in (numeric or []) if c in m.columns]
    out = []
    for t, d in m.groupby(target):
        d = d.copy()
        y = pd.to_numeric(d[value], errors="coerce").to_numpy(float)
        d["estimate_raw"] = y
        d["adjusted_for"] = ""
        d["estimate_adjusted"] = np.nan
        X = [pd.to_numeric(d[c], errors="coerce").to_numpy(float) for c in numeric]
        if X:
            Xm = np.c_[[x - np.nanmean(x) for x in X]].T
            ok = np.isfinite(y) & np.isfinite(Xm).all(1)
            if ok.sum() > len(numeric) + 2:
                b = np.linalg.lstsq(np.c_[np.ones(ok.sum()), Xm[ok]], y[ok], rcond=None)[0]
                adj = np.full(len(y), np.nan)
                adj[ok] = y[ok] - Xm[ok] @ b[1:]
                d["estimate_adjusted"] = adj
                d["adjusted_for"] = "+".join(numeric) + " (linear, centred)"
        if strata and strata in d.columns:
            d["stratum"] = d[strata].fillna(NOT_DECLARED)
            d["stratum_median"] = d.groupby("stratum")["estimate_raw"].transform("median")
        out.append(d)
    return pd.concat(out, ignore_index=True) if out else m


# ------------------------------------------------------------------------------------------------ control spread / locus table
def control_spread(controls: pd.DataFrame | None, value="estimate", kind_col="control_kind"):
    """SD among individuals of the control estimates (expected 1), per control kind (single_copy / multi_copy).
    controls rows: sample, control_kind, estimate (one row per individual and control set or part)."""
    if controls is None or not len(controls):
        return {}
    c = controls.copy()
    if kind_col not in c.columns:
        c[kind_col] = "single_copy"
    return {k: float(pd.to_numeric(d[value], errors="coerce").std(ddof=1)) for k, d in c.groupby(kind_col)}


def locus_table(est, value="estimate", target="target", sample="sample", family="family", controls=None,
                orthogonal=None, dependency=None, array_targets=(), control_depth="control_depth", state="state"):
    """One row per target (acceptance row 3): n fish, n families, among-fish SD, among-family SD of family medians,
    control SD (single-copy; multi-copy for array targets), orthogonal check (declared), dependency, ranges."""
    sp = control_spread(controls)
    orth = {}
    if orthogonal is not None and len(orthogonal):
        for r in orthogonal.itertuples(index=False):
            orth[str(r[0])] = str(r[1])
    dep = {} if dependency is None or not len(dependency) else dict(zip(dependency[target].astype(str), dependency.dependency_class))
    rows = []
    for t, d in est.groupby(target):
        v = pd.to_numeric(d[value], errors="coerce")
        fam = d[family].fillna("").astype(str) if family in d.columns else pd.Series([""] * len(d), index=d.index)
        fm = v.groupby(fam[fam != ""]).median() if (fam != "").any() else pd.Series(dtype=float)
        is_array = str(t) in set(map(str, array_targets))
        csd = sp.get("multi_copy" if is_array else "single_copy", np.nan)
        cd = pd.to_numeric(d[control_depth], errors="coerce") if control_depth in d.columns else pd.Series(dtype=float)
        rows.append({target: t, "n_individuals": int(v.notna().sum()), "n_not_assessed": int(v.isna().sum()),
                     "n_families": int(fm.size) if fm.size else 0,
                     "min": v.min(), "median": v.median(), "max": v.max(), "among_individual_sd": v.std(ddof=1),
                     "among_family_sd_of_medians": fm.std(ddof=1) if fm.size >= 2 else np.nan,
                     "control_kind": ("multi_copy (GC-matched)" if is_array else "single_copy (GC-matched)"),
                     "control_sd": csd if np.isfinite(csd) else np.nan,
                     "control_sd_note": "" if np.isfinite(csd) else ("no multi-copy control estimates (C20 NOT_RUN)" if is_array
                                                                     else "no control estimates given"),
                     "spread_over_control_sd": (v.std(ddof=1) / csd) if np.isfinite(csd) and csd > 0 else np.nan,
                     "orthogonal_check": orth.get(str(t), NOT_DECLARED),
                     "dependency_class": dep.get(str(t), ""),
                     "control_depth_min": cd.min() if len(cd) else np.nan, "control_depth_max": cd.max() if len(cd) else np.nan,
                     "unit": "copy equivalents relative to the reference (not copy number)",
                     "copy_number_status": ("orthogonal check declared" if orth.get(str(t), NOT_DECLARED) not in (NOT_DECLARED, "no", "")
                                            else "not established as copy number")})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ depth comments
def rel_se_from_row(est, lo, hi, expected_obs=None, n_regions=None):
    """Relative standard error of an estimate: from its 95 % interval when given, else Poisson from the expected
    number of word observations (1 / sqrt(n))."""
    if np.isfinite(lo) and np.isfinite(hi) and est > 0:
        if n_regions is not None and np.isfinite(n_regions) and n_regions >= 2:      # t limits; the lower one may be cut at 0
            from scipy.stats import t as student
            return (hi - est) / (student.ppf(0.975, int(n_regions) - 1) * est), "interval (one region left out, t limits)"
        return (hi - lo) / (2 * 1.96 * est), "interval (region bootstrap)"
    if expected_obs is not None and np.isfinite(expected_obs) and expected_obs > 0:
        return 1.0 / np.sqrt(expected_obs), "Poisson (expected word observations)"
    return np.nan, "no precision input"


def depth_comments(est, value="estimate", target="target", sample="sample", control_depth="control_depth",
                   lo="lo", hi="hi", expected_obs="expected_obs", raw="raw_value", normalisation="normalisation",
                   control_sd=None, min_control_depth=DEFAULT_MIN_CONTROL_DEPTH, low_cut=LOW_CUT, state="state"):
    """Per individual x target (rule 11, normalisation and depth): normalisation named, raw beside normalised, control
    depth, testability (control depth < minimum and value under the low cut -> NOT_TESTABLE, never 0), expected
    precision at that depth, inside / outside the control spread, and whether the value would stay on the same side of
    the low cut at the lowest control depth of the cohort. Precision model: counting noise scales as 1 / sqrt(depth)
    (rel_se(d_min) = rel_se(d) x sqrt(d / d_min)); stated in every row."""
    e = est.copy()
    cd = pd.to_numeric(e[control_depth], errors="coerce") if control_depth in e.columns else pd.Series(np.nan, index=e.index)
    dmin = float(np.nanmin(cd)) if cd.notna().any() else np.nan
    dmax = float(np.nanmax(cd)) if cd.notna().any() else np.nan
    out = []
    for i, r in e.iterrows():
        v = pd.to_numeric(pd.Series([r.get(value)]), errors="coerce").iloc[0]
        d = cd.loc[i]
        L = pd.to_numeric(pd.Series([r.get(lo, np.nan)]), errors="coerce").iloc[0]
        H = pd.to_numeric(pd.Series([r.get(hi, np.nan)]), errors="coerce").iloc[0]
        xo = pd.to_numeric(pd.Series([r.get(expected_obs, np.nan)]), errors="coerce").iloc[0]
        rse, basis = rel_se_from_row(v, L, H, xo, pd.to_numeric(pd.Series([r.get("interval_regions", np.nan)]), errors="coerce").iloc[0])
        testable = bool(np.isfinite(d) and d >= min_control_depth)
        st = r.get(state, "")
        if not testable and (not np.isfinite(v) or v < low_cut):
            st_rule = "NOT_TESTABLE"
            why = f"control depth {d:.3g} < {min_control_depth:g} and value under {low_cut:g} (never read as 0)" if np.isfinite(d) \
                else "control depth missing"
        elif not testable:
            st_rule = "VALUE_ABOVE_CUT_AT_LOW_CONTROL_DEPTH"
            why = f"control depth {d:.3g} < {min_control_depth:g}: value kept, precision low"
        else:
            st_rule, why = "TESTABLE", ""
        inside = np.nan
        if control_sd is not None and np.isfinite(control_sd) and np.isfinite(v):
            inside = bool(abs(v - 1.0) <= 1.96 * control_sd)
        hold = np.nan
        if np.isfinite(rse) and np.isfinite(v) and np.isfinite(d) and np.isfinite(dmin) and dmin > 0 and d > 0:
            rse_min = rse * np.sqrt(d / dmin)
            lo_m, hi_m = v * (1 - 1.96 * rse_min), v * (1 + 1.96 * rse_min)
            side = v >= low_cut
            hold = bool((lo_m > low_cut) if side else (hi_m < low_cut))
        else:
            rse_min = np.nan
        out.append({sample: r[sample], target: r[target], "normalisation": r.get(normalisation, NOT_DECLARED),
                    "raw_value": r.get(raw, np.nan), "normalised_value": v, "control_depth": d,
                    "cohort_control_depth_min": dmin, "cohort_control_depth_max": dmax,
                    "testability": st_rule, "testability_reason": why, "state_in_input": st,
                    "expected_rel_se_at_this_depth": rse, "precision_basis": basis,
                    "inside_control_spread_of_1": inside,
                    "expected_rel_se_at_cohort_min_depth": rse_min,
                    "holds_at_cohort_min_depth": hold,
                    "min_depth_method": "precision model: counting noise ~ 1 / sqrt(depth); not a downsampling",
                    "depth_comment": _comment(v, d, rse, inside, hold, st_rule, dmin)})
    return pd.DataFrame(out)


def _comment(v, d, rse, inside, hold, st_rule, dmin):
    if st_rule == "NOT_TESTABLE":
        return "not testable at this control depth"
    parts = []
    if np.isfinite(rse):
        parts.append(f"expected precision +-{100 * 1.96 * rse:.0f} % at control depth {d:.3g}")
    if inside is True:
        parts.append("inside the control spread (not distinguishable from reference dosage by the controls)")
    elif inside is False:
        parts.append("outside the control spread")
    if hold is True:
        parts.append(f"same side of the low cut at the cohort's lowest control depth ({dmin:.3g})")
    elif hold is False:
        parts.append(f"would not be decided at the cohort's lowest control depth ({dmin:.3g})")
    return "; ".join(parts) if parts else "no precision input"


def depth_range_line(est, control_depth="control_depth"):
    if control_depth not in est.columns:
        return "# depth range: control depth not in the input"
    cd = pd.to_numeric(est[control_depth], errors="coerce")
    return f"# control depth range of the cohort: {cd.min():.3g} - {cd.max():.3g} (median {cd.median():.3g}, n {int(cd.notna().sum())})"


# ------------------------------------------------------------------------------------------------ saturation / reference bias
def saturation_check(words: pd.DataFrame, sample="sample", target="target", mult="multiplicity", count="count",
                     expected="expected", split=None, tol=0.2):
    """C24: per sample x target, the dosage from words of low genome multiplicity against high multiplicity
    (ratio of sums each, count / (multiplicity x expected)). split = multiplicity threshold (default: the median of the
    target's words). A ratio outside 1 +- tol flags a ceiling or a multiplicity error. Rows carry both values."""
    rows = []
    for (s, t), d in words.groupby([sample, target]):
        m = d[mult].astype(float)
        thr = float(np.median(m)) if split is None else float(split)
        lo_, hi_ = d[m <= thr], d[m > thr]
        def ros(x):
            den = (x[mult].astype(float) * x[expected].astype(float)).sum()
            return x[count].astype(float).sum() / den if den > 0 else np.nan
        a, b = ros(lo_), ros(hi_)
        ratio = b / a if (np.isfinite(a) and a > 0 and np.isfinite(b)) else np.nan
        rows.append({sample: s, target: t, "control_id": "C24", "multiplicity_split": thr, "n_words_low_mult": len(lo_),
                     "n_words_high_mult": len(hi_), "dosage_low_mult_words": a, "dosage_high_mult_words": b,
                     "high_over_low": ratio,
                     "flag": ("" if not np.isfinite(ratio) or abs(ratio - 1) <= tol else
                              "SATURATION_OR_CEILING" if ratio < 1 else "HIGH_MULT_EXCESS"),
                     "state": "RUN" if len(lo_) and len(hi_) else "NOT_RUN",
                     "reason": "" if len(lo_) and len(hi_) else "words of one multiplicity class only"})
    return pd.DataFrame(rows)


def reference_bias_table(est, specific_level, shared_level, value="estimate", sample="sample", level="level",
                         group="group", member_map=None):
    """Copy-specific words against words shared by all copies, reported apart (acceptance row 6). est: nkmer estimate
    rows; specific_level: level whose groups are single copies (sum over the cluster), shared_level: the cluster level.
    member_map: {copy group: cluster group}. Rows per sample x cluster: sum of copy-specific dosages, shared-word dosage,
    difference. A total that stays constant while the specific sum rises reads as reference bias, not as gain."""
    e = est.copy()
    sp = e[e[level] == specific_level].copy()
    sh = e[e[level] == shared_level].copy()
    if member_map:
        sp["cluster"] = sp[group].map(member_map)
    else:
        sp["cluster"] = sp[group]
    a = sp.groupby([sample, "cluster"])[value].sum(min_count=1).rename("dosage_copy_specific_words_sum").reset_index()
    b = sh.rename(columns={group: "cluster", value: "dosage_shared_words"})[[sample, "cluster", "dosage_shared_words"]]
    m = a.merge(b, on=[sample, "cluster"], how="outer")
    m["shared_minus_specific"] = m.dosage_shared_words - m.dosage_copy_specific_words_sum
    m["reading"] = "two word classes reported apart; a constant shared total with a rising specific sum is reference bias, not gain"
    return m


def header_lines(sampling_line, confounders_declared, controls_header=(), extra=()):
    lines = [f"# sampling: {sampling_line}"]
    lines.append("# confounders: " + ("declared table given; computed: control depth, GC bias" if confounders_declared
                                      else f"{CONFOUNDERS_NOT_DECLARED}; computed: control depth, GC bias"))
    lines += list(controls_header) + list(extra)
    lines.append("# estimates are copy equivalents relative to the reference, never copy numbers")
    return lines
