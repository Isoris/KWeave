"""Two-group relationships of a unit table (port of lane WL59 s1 / s2 / v11_fixes, 6 Dec 2026; worked example of the
lane: two configuration groups of one gene cluster). Nothing here names a family: the units, the two groups and the
exclusion layers are columns passed in.

    containment       directional: share of (a in A, b in B) pairs in which every unit with a supported absence in b is
                      also absent in a ("the absences of B are contained in those of A"), with the random-label null
                      (group sizes kept, permutations); per group: individuals with any absence, units carrying absences
    profiles          Jaccard (represented units at the cut), Bray-Curtis, difference profile per unit (repconfig of WL58)
    total_composition total dosage and composition (dosage / total of the individual) reported apart
    classifier        held-out diagonal LDA on composition features (primary) and on dosage features (consistency only):
                      AUC, d', balanced accuracy, errors; leakage statement (the label-defining variable against the sum of
                      the features; AUC of the plain sum, no training)
    leave_outs        every value of every declared layer column (block, OG, architecture ...) excluded in turn: relative d'
                      loss and errors
Result labels: every number is ESTIMATED when the gate table has a control of C11-C19 that did not pass, or when no gate
table is given ('gate not given'); COMPUTED only when every gate control of the units passed (lane WL59: "every number is
still ESTIMATED, because gates C11-C19 were not tested"). Dosage is in copy equivalents, never copy number.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import repconfig as RC

ABSENT_DEFAULT = ("supported absence", "absent", "NOT_FOUND")


def standardise(Xtr, Xte):
    m = Xtr.mean(0)
    s = Xtr.std(0, ddof=1)
    s = np.where(s > 1e-12, s, 1.0)
    return (Xtr - m) / s, (Xte - m) / s


def dlda_fit_score(Xtr, ytr, Xte):
    """Diagonal LDA, equal priors; score = log-likelihood ratio (class 1 vs class 0) (lane common.py, unchanged)."""
    Ztr, Zte = standardise(Xtr, Xte)
    m0, m1 = Ztr[ytr == 0].mean(0), Ztr[ytr == 1].mean(0)
    r = np.concatenate([Ztr[ytr == 0] - m0, Ztr[ytr == 1] - m1])
    v = (r ** 2).sum(0) / max(len(ytr) - 2, 1)
    v = np.where(v > 1e-6, v, 1e-6)
    return (((Zte - m0) ** 2 - (Zte - m1) ** 2) / (2 * v)).sum(1)


def auc(score, y):
    s1, s0 = score[y == 1], score[y == 0]
    if len(s1) == 0 or len(s0) == 0:
        return np.nan
    gt = (s1[:, None] > s0[None, :]).sum() + 0.5 * (s1[:, None] == s0[None, :]).sum()
    return float(gt / (len(s1) * len(s0)))


def dprime(score, y):
    s1, s0 = score[y == 1], score[y == 0]
    if len(s1) < 2 or len(s0) < 2:
        return np.nan
    sp = np.sqrt(((len(s1) - 1) * s1.var(ddof=1) + (len(s0) - 1) * s0.var(ddof=1)) / (len(s1) + len(s0) - 2))
    return float((s1.mean() - s0.mean()) / sp) if sp > 0 else np.inf


def bal_acc(score, y):
    p = score > 0
    return float(0.5 * ((p[y == 1]).mean() + (~p[y == 0]).mean()))


def gate_label(gate: pd.DataFrame | None, controls=("C11", "C12", "C13", "C14", "C15", "C16", "C17", "C18", "C19")):
    """('COMPUTED' | 'ESTIMATED', reason) from a gate table (nkmer gate rows: control_id, gate_state[, sample, target])."""
    if gate is None or not len(gate):
        return "ESTIMATED", "gate not given: gate controls C11-C19 untested"
    g = gate[gate.control_id.isin(controls)]
    bad = sorted(set(g.control_id[~g.gate_state.astype(str).isin(["PASS", "PASS_REPORTED"])]))
    missing = sorted(set(controls) - set(g.control_id))
    if bad or missing:
        return "ESTIMATED", "gate controls not passed: " + ",".join(bad + [f"{m} (no row)" for m in missing])
    return "COMPUTED", "every gate control C11-C19 passed"


def containment(St, y, absent=ABSENT_DEFAULT, n_perm=2000, seed=20261206):
    """St: (individuals x units) state strings; y: 0 = group A (the one whose absences may contain B's), 1 = group B.
    Pairs (a, b): contained when no unit is absent in b and represented in a. Null: labels permuted, group sizes kept
    (sampling: n_perm permutations of the labels, numpy default_rng(seed))."""
    A = np.isin(St, list(absent))
    R = ~A

    def stat(lab):
        L, U = np.where(lab == 0)[0], np.where(lab == 1)[0]
        if not len(L) or not len(U):
            return np.nan, 0, 0
        hits = (R[L][:, None, :] & A[U][None, :, :]).sum(2) == 0
        return float(hits.mean()), int(hits.sum()), hits.size
    obs, n_hit, n_pair = stat(y)
    rng = np.random.default_rng(seed)
    null = np.array([stat(rng.permutation(y))[0] for _ in range(n_perm)])
    per_group = {}
    for g in (0, 1):
        m = y == g
        per_group[g] = dict(n_individuals=int(m.sum()), n_with_any_absence=int(A[m].any(1).sum()),
                            units_with_absences=np.flatnonzero(A[m].any(0)).tolist())
    return dict(containment=obs, n_contained_pairs=n_hit, n_pairs=n_pair, null_mean=float(np.nanmean(null)),
                null_p05=float(np.nanpercentile(null, 5)), null_p95=float(np.nanpercentile(null, 95)),
                share_null_ge_observed=float(np.nanmean(null >= obs)) if np.isfinite(obs) else np.nan,
                P=(1 + int((null >= obs).sum())) / (n_perm + 1) if np.isfinite(obs) else np.nan,
                degenerate=bool(per_group[1]["n_with_any_absence"] == 0),
                per_group=per_group)


def classifier(X, y, train, kind="composition", keep=None):
    """Held-out diagonal LDA. X (individuals x units, finite), y in {0, 1}, train bool mask (the rest = test)."""
    keep = np.arange(X.shape[1]) if keep is None else np.asarray(keep)
    Z = X[:, keep]
    if kind == "composition":
        tot = Z.sum(1, keepdims=True)
        Z = np.where(tot > 0, Z / np.where(tot > 0, tot, 1.0), np.nan)
    te = ~train
    s = dlda_fit_score(Z[train], y[train], Z[te])
    yt = y[te]
    return dict(kind=kind, n_features=len(keep), n_train=int(train.sum()), n_test=int(te.sum()), held_out_auc=auc(s, yt),
                held_out_dprime=dprime(s, yt), held_out_balanced_accuracy=bal_acc(s, yt), n_test_errors=int(((s > 0).astype(int) != yt).sum()))


def leakage(X, y, label_variable):
    """The label-defining variable against the plain sum of the features, and the AUC of the plain sum (no training)."""
    s = X.sum(1)
    r = float(np.corrcoef(s, label_variable)[0, 1]) if np.std(label_variable) > 0 and np.std(s) > 0 else np.nan
    return dict(r_label_variable_vs_feature_sum=r, auc_of_plain_feature_sum=auc(s, y),
                statement=("labels derived from a variable that the features sum to: a classifier on dosage features reads the "
                           "label back; composition features (total removed) are the primary evidence"))


def leave_outs(X, y, train, layers: pd.DataFrame, units, kind="composition"):
    """Every value of every layer column excluded in turn (units of that value removed): relative d' loss against all units."""
    base = classifier(X, y, train, kind)
    rows = []
    u = list(units)
    L = layers.set_index(layers.columns[0]).reindex(u)
    for col in L.columns:
        for val in sorted(set(x for v in L[col].dropna().astype(str) for x in v.split(";") if x)):
            excl = np.array([val in str(v).split(";") for v in L[col].fillna("")])
            keep = np.flatnonzero(~excl)
            if len(keep) < 2 or excl.sum() == 0:
                continue
            r = classifier(X, y, train, kind, keep)
            rows.append(dict(layer=col, excluded=val, n_units_excluded=int(excl.sum()), held_out_auc=r["held_out_auc"],
                             held_out_dprime=r["held_out_dprime"], n_test_errors=r["n_test_errors"],
                             relative_dprime_loss=(1 - r["held_out_dprime"] / base["held_out_dprime"])
                             if np.isfinite(base["held_out_dprime"]) and base["held_out_dprime"] else np.nan))
    return base, pd.DataFrame(rows)


def run(dos: pd.DataFrame, groups: dict, group_names, train=None, layers=None, label_variable=None, cut=0.5, n_perm=2000,
        seed=20261206, state_col="state", sample="sample", unit="unit", value="dosage", absent=ABSENT_DEFAULT):
    """All tables of one two-group relationship analysis. groups: {sample: group name}; group_names: (A, B)."""
    a, b = group_names
    d = dos.copy()
    d[sample] = d[sample].astype(str)
    d = d[d[sample].map(groups).isin([a, b])]
    X = d.pivot_table(index=sample, columns=unit, values=value, aggfunc="mean")
    units = list(X.columns)
    samples = list(X.index)
    y = np.array([0 if groups[s] == a else 1 for s in samples])
    out = {}
    Xa = X.to_numpy(float)
    complete = np.isfinite(Xa).all(1)
    out["not_assessed"] = pd.DataFrame(dict(sample=np.array(samples)[~complete], reason="a unit without a value (not assessed, never 0)"))
    if state_col in d.columns:
        St = d.pivot_table(index=sample, columns=unit, values=state_col, aggfunc="first").reindex(index=samples, columns=units).fillna("").to_numpy(str)
        c = containment(St, y, absent, n_perm, seed)
        out["containment"] = pd.DataFrame([dict(group_A=a, group_B=b, containment_of_B_absences_in_A=c["containment"],
                                                n_contained_pairs=c["n_contained_pairs"], n_pairs=c["n_pairs"], null_mean=c["null_mean"],
                                                null_p05=c["null_p05"], null_p95=c["null_p95"], share_null_ge_observed=c["share_null_ge_observed"], P=c["P"],
                                                degenerate_no_absence_in_B=c["degenerate"],
                                                individuals_A_with_absence=c["per_group"][0]["n_with_any_absence"],
                                                individuals_B_with_absence=c["per_group"][1]["n_with_any_absence"],
                                                units_with_absences_A=";".join(str(units[i]) for i in c["per_group"][0]["units_with_absences"]),
                                                units_with_absences_B=";".join(str(units[i]) for i in c["per_group"][1]["units_with_absences"]),
                                                null=f"labels permuted, group sizes kept, {n_perm} permutations, numpy default_rng({seed})",
                                                reading="directional containment of absence patterns; not ancestry")])
    Xc = Xa[complete]
    yc = y[complete]
    pa, pb = RC.group_profile(Xc[yc == 0]), RC.group_profile(Xc[yc == 1])
    rs = RC.relationship_summary(Xc[yc == 0], Xc[yc == 1], cut)
    out["profiles"] = pd.DataFrame([dict(group_A=a, group_B=b, cut=cut, **{k: v for k, v in rs.items() if np.isscalar(v) or isinstance(v, str)})])
    dp = RC.difference_profile(Xc[yc == 0], Xc[yc == 1])
    dp = pd.DataFrame(dp) if not isinstance(dp, pd.DataFrame) else dp
    dp.insert(0, unit, units[:len(dp)])
    out["difference_profile"] = dp
    tot = Xa.sum(1)
    comp = Xa / np.where(tot > 0, tot, np.nan)[:, None]
    tc = pd.DataFrame(comp, index=samples, columns=units).stack().rename("composition").reset_index()
    tc.columns = [sample, unit, "composition"]
    tc = tc.merge(pd.DataFrame({sample: samples, "total_dosage": tot, "group": [groups[s] for s in samples]}), on=sample)
    out["total_and_composition"] = tc
    if train is not None:
        tr = np.array([bool(train.get(s, False)) for s in samples])[complete]
        rows = [classifier(Xc, yc, tr, "composition"), classifier(Xc, yc, tr, "dosage")]
        rows[0]["role"], rows[1]["role"] = "primary (total removed)", "consistency check only"
        out["classifier"] = pd.DataFrame(rows)
        if label_variable is not None:
            lv = np.array([label_variable.get(s, np.nan) for s in samples], float)[complete]
            out["leakage"] = pd.DataFrame([leakage(Xc, yc, lv)])
        if layers is not None and len(layers):
            _, lo = leave_outs(Xc, yc, tr, layers, units)
            out["leave_outs"] = lo
    return out
