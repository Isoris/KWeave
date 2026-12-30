"""`measure class-state-test`: does the low state, or the share of found words, of a copy follow the class of the individuals in its region, within full-sib families?
(port of the karyotype test behind Extended Data Fig. 3 of MS2B, script fam2.py of lane WL155; WL142, 29 Dec 2026; the page itself is `class-state-page`)

Example of a class: the karyotype of an inversion, 0, 1 or 2 copies of one arrangement. Tables (TSV; coordinates 0-based half-open)
  copies    copy_id, contig, start0, end [, readable (yes / no), group (for the summary, e.g. single copy, cluster copy)]
  regions   region, contig, start0, end        a copy is tested in every region that holds the whole copy
  members   region, individual, class          class = a number, or a word that --scores turns into one; empty = not known, the individual is left out of the region
  cells     copy_id, individual, share_found, dosage [, state]      state of a cell: rule of `class-state-page` and `copy-matrix-page`
  families  individual, family                 an individual without a family is left out and counted

Test   sum over individuals of (value - mean of its family) x (class - mean of its family), two-sided. The classes are permuted inside families, so a difference between families can never give a small P.
       P = (1 + permutations at least as extreme) / (1 + permutations). One Benjamini-Hochberg correction over all copies and regions, for each of the two values.
low    1 = low, 0 = found or unclear; a cell that was not measured is left out, never 0. Tested when the low state varies within at least one family.
       Tested when the share, relative to the other copies, varies within at least one family.
share  share of found words minus the median of all readable copies of the region in the same individual (rule of the lane)
share_alone  the same share without the median, for comparison
Limits
  the share of found words falls with every sequence difference: single-copy genes in the same region follow an arrangement too. Compare the groups in _GROUPS before anything is said about gene copies;
  the median can move by itself: when many copies of a region follow the class, an unchanged copy gets a small P_share. Read it together with P_share_alone, and never as a proof for one copy;
  low is a missing or a diverged copy: the test cannot tell which;
  copies in one region share its classes: they are not independent, and one event can give many copies with a small P (columns low_individuals and same_low_set);
  a copy whose low state varies only in families with one class carries no information: its P is 1 and it still counts in the correction (rule of the lane; column informative);
  a copy that crosses the border of a region is not tested there (column copies_over_the_border of REGIONS)."""
from __future__ import annotations

import sys
import zlib

import numpy as np
import pandas as pd

from . import ports
from .ports_copymatrix import number, rule, yes
from .ports_lowcall import _need, _tsv
from .runrecord import STRICT, Run
from .variability import orderings

EXPERIMENTAL = "[EXPERIMENTAL]"
TESTED = "tested"
MISSING = {"-", ".", "na", "n/a", "nan", "none", "null", "unknown", "?"}
SHARES = ("share", "share_alone")


def bh(p):
    """Benjamini-Hochberg; empty values stay empty"""
    p = np.asarray(p, float)
    q, i = np.full(len(p), np.nan), np.flatnonzero(np.isfinite(p))
    if len(i):
        o = i[np.argsort(p[i], kind="stable")]
        q[o] = np.minimum(np.minimum.accumulate((p[o] * len(o) / np.arange(1, len(o) + 1))[::-1])[::-1], 1)
    return q


def centre(x, fam):
    x = np.array(x, float)
    for u in np.unique(fam):
        m = fam == u
        x[..., m] -= x[..., m].mean(-1, keepdims=True)
    return x


def permuted(score, fam, seg, n, rng):
    """n rows of centred classes, permuted inside every family that holds more than one class"""
    p = np.tile(centre(score, fam), (n, 1))
    for u in seg:
        m = np.flatnonzero(fam == u)
        p[:, m] = rng.permuted(p[:, m], axis=1)
    return p


def test(Y, score, fam, n, rng_of):
    """Y copies x individuals, NaN = not measured -> per copy: P, slope within families, families with two classes, families in which the value varies, families with both. Copies with the same measured individuals share their permutations"""
    c = len(Y)
    out = dict(P=np.full(c, np.nan), slope=np.full(c, np.nan), individuals=np.isfinite(Y).sum(1), two=np.zeros(c, int), varies=np.zeros(c, int), both=np.zeros(c, int))
    masks, k = np.unique(np.isfinite(Y), axis=0, return_inverse=True)
    for j, m in enumerate(masks):
        i, f, s = np.flatnonzero(k.ravel() == j), fam[m], score[m]
        if not m.any():
            continue
        U = np.unique(f)
        seg = [u for u in U if np.ptp(s[f == u]) > 0]
        y = Y[i][:, m]
        v = np.array([np.ptp(y[:, f == u], axis=1) > 1e-9 for u in U])                    # families x copies
        out["two"][i], out["varies"][i], out["both"][i] = len(seg), v.sum(0), v[[u in seg for u in U]].sum(0)
        if not seg:
            continue
        yc, sc = centre(y, f), centre(s, f)
        obs, p = yc @ sc, permuted(s, f, seg, n, rng_of(m))
        near = 1e-10 * (np.abs(yc) @ np.abs(sc))                                           # equal up to rounding, on the scale of the values
        out["P"][i] = (1 + (np.abs(yc @ p.T) >= (np.abs(obs) - near)[:, None]).sum(1)) / (n + 1)
        out["slope"][i] = obs / (sc @ sc)
    return out


def scores(M, given):
    """class -> number"""
    if given:
        try:
            S = {k.strip(): float(v) for k, v in (x.rsplit("=", 1) for x in given.split(","))}
        except ValueError:
            sys.exit("--scores: write class=number, joined by commas")
        if len(S) != given.count(",") + 1 or not np.isfinite(list(S.values())).all():
            sys.exit("--scores: every class once, with a finite number")
        miss = sorted(set(M["class"]) - set(S) - {""})
        if miss:
            sys.exit(f"--scores: class {miss[0]} of --members has no number")
        return M["class"].map(lambda x: S.get(x, np.nan)).astype(float)
    v = pd.to_numeric(M["class"].replace("", np.nan), errors="coerce")
    if (v.isna() & (M["class"] != "")).any():
        sys.exit(f"--members: class {M['class'][v.isna() & (M['class'] != '')].iloc[0]} is no number: give --scores")
    if np.isinf(v).any():
        sys.exit("--members: a class must be a finite number")
    return v.astype(float)


def load(a):
    C, R, M, X, F = (_tsv(p, dtype=str, keep_default_na=False) for p in (a.copies, a.regions, a.members, a.cells, a.families))
    for d, need, key, n in ((C, ["copy_id", "contig", "start0", "end"], ["copy_id"], "--copies"), (R, ["region", "contig", "start0", "end"], ["region"], "--regions"), (M, ["region", "individual", "class"], ["region", "individual"], "--members"),
                            (X, ["copy_id", "individual", "share_found", "dosage"], ["copy_id", "individual"], "--cells"), (F, ["individual", "family"], ["individual"], "--families")):
        _need(d, need, n)
        if not len(d):
            sys.exit(f"{n}: no row")
        if (d[key] == "").any().any():
            sys.exit(f"{n}: a row without {' / '.join(key)}")
        if d.duplicated(key).any():
            sys.exit(f"{n}: {' / '.join(d.loc[d.duplicated(key), key].iloc[0])} occurs twice")
    for v, n in ((F.family, "--families: family"), (R.region, "--regions: region"), (C.contig, "--copies: contig"), (R.contig, "--regions: contig")):
        bad = v[v.str.strip().str.lower().isin(MISSING) | ((v != "") & (v.str.strip() == ""))]
        if len(bad):
            sys.exit(f"{n} {bad.iloc[0]!r} is a word for a missing value, not a name: leave the cell empty")
    for d, n in ((C, "--copies"), (R, "--regions")):
        for c in ("start0", "end"):
            d[c] = number(d[c], f"{n} {c}")
        if (d.start0.isna() | d.end.isna() | (d.end <= d.start0) | (d.start0 % 1 > 0) | (d.end % 1 > 0)).any():
            sys.exit(f"{n}: whole numbers with end above start0 expected")
        d[["start0", "end"]] = d[["start0", "end"]].astype(np.int64)
    for v, known, n in ((M.region, R.region, "--members: region"), (X.copy_id, C.copy_id, "--cells: copy")):
        x = set(v) - set(known)
        if x:
            sys.exit(f"{n} {min(x)} is not in its table")
    C["readable"] = [v is not False for v in yes(C.readable, "--copies readable")] if "readable" in C else True
    C["group"] = C.group if "group" in C else ""
    M["score"] = scores(M, a.scores)
    for c in ("share_found", "dosage"):
        X[c] = number(X[c], f"--cells {c}")
    if (X.share_found > 1).any():
        sys.exit("--cells share_found: a share lies between 0 and 1")
    X["state"] = rule(X.copy_id.map(C.set_index("copy_id").readable), X.share_found, X.dosage, a.min_found, a.low_dosage, X.state if "state" in X else None)
    return C, R, M, X, F


def run_tests(C, R, M, X, F, permutations=9999, seed=1, min_copies=5, min_individuals=10, rng_of=None):
    """-> rows of the copies, rows of the regions. rng_of(region, mask) -> generator (tests against another program)"""
    rng_of = rng_of or (lambda region, mask: np.random.default_rng([seed, zlib.crc32(region.encode()), zlib.crc32(np.packbits(mask).tobytes()), len(mask)]))
    ind = sorted(set(X.individual))
    at = {x: i for i, x in enumerate(ind)}
    rows_of = {c: i for i, c in enumerate(C.copy_id)}
    ci, xi = X.copy_id.map(rows_of).values, X.individual.map(at).values
    share, dose, low = (np.full((len(C), len(ind)), np.nan) for _ in range(3))
    share[ci, xi], dose[ci, xi] = X.share_found, X.dosage
    low[ci, xi] = np.where(X.state.isin(["found", "low", "unclear"]), (X.state == "low").astype(float), np.nan)
    fam = pd.Series(ind).map(F.set_index("individual").family).fillna("").values.astype(str)
    levels = sorted(set(M.score.dropna()))
    T, G, ways = [], [], [0]
    for r in R.itertuples():
        i = np.flatnonzero(C.readable.values & (C.contig == r.contig).values & (C.start0 >= r.start0).values & (C.end <= r.end).values)
        over = C.readable.values & (C.contig == r.contig).values & (C.start0 < r.end).values & (C.end > r.start0).values
        known = M[(M.region == r.region) & M.score.notna()].individual
        sc = pd.Series(ind).map(M[M.region == r.region].set_index("individual").score).values.astype(float)
        use = np.isfinite(sc) & (fam != "")
        g = dict(region=r.region, contig=r.contig, start0=r.start0, end=r.end, copies_readable=len(i), copies_over_the_border=int(over.sum()) - len(i), individuals=int(use.sum()), left_out_no_class=int((~np.isfinite(sc)).sum()), left_out_no_family=int((np.isfinite(sc) & (fam == "")).sum()), left_out_no_cell=len(set(known) - set(ind)),
                 families=len(set(fam[use])), families_two_classes=sum(np.ptp(sc[use & (fam == u)]) > 0 for u in set(fam[use])))
        g["state"] = f"not_tested_fewer_than_{min_copies}_copies" if len(i) < min_copies else f"not_tested_fewer_than_{min_individuals}_individuals" if use.sum() < min_individuals else "not_tested_no_family_with_two_classes" if not g["families_two_classes"] else TESTED
        G.append(g)
        if g["state"] != TESTED:
            continue
        ways.append(orderings(sc[use], fam[use]))
        L, S = low[i][:, use], share[i][:, use]
        with np.errstate(all="ignore"):
            some = np.isfinite(S).any(0)
            med = np.full(S.shape[1], np.nan)
            med[some] = np.nanmedian(S[:, some], 0)
        memo = {}

        def rng(mask, region=r.region):
            k = mask.tobytes()
            if k not in memo:
                memo[k] = rng_of(region, mask)
            return _Copy(memo[k])
        a, b, c = (test(y, sc[use], fam[use], permutations, rng) for y in (L, S - med, S))
        for x, j in enumerate(i):
            t = dict(region=r.region, copy_id=C.copy_id[j], group=C.group[j], contig=C.contig[j], start0=C.start0[j], end=C.end[j], individuals=a["individuals"][x], families_two_classes=a["two"][x], low=int(np.nansum(L[x])),
                     state_low="not_measured" if not a["individuals"][x] else "not_tested_no_family_with_two_classes" if not a["two"][x] else "not_tested_low_never_varies_in_a_family" if not a["varies"][x] else TESTED)
            for k, z in zip(SHARES, (b, c)):
                t["state_" + k] = "not_measured" if not z["individuals"][x] else "not_tested_no_family_with_two_classes" if not z["two"][x] else f"not_tested_{k}_never_varies_in_a_family" if not z["varies"][x] else TESTED
            ok = t["state_low"] == TESTED
            t.update(informative=("yes" if a["both"][x] else "no") if ok else "", low_change_per_class=a["slope"][x] if ok else np.nan, P_low=a["P"][x] if ok else np.nan)
            for k, z in zip(SHARES, (b, c)):
                on = t["state_" + k] == TESTED
                t.update({k + "_change_per_class": z["slope"][x] if on else np.nan, "P_" + k: z["P"][x] if on else np.nan})
            for s in levels:
                m = use & (sc == s)
                k = np.format_float_positional(s, trim="-")
                w = m & np.isfinite(low[j])
                t.update({"n_" + k: int(w.sum()), "low_" + k: int(np.nansum(low[j][w])), "share_" + k: np.nanmedian(share[j][m]) if np.isfinite(share[j][m]).any() else np.nan, "dosage_" + k: np.nanmedian(dose[j][m]) if np.isfinite(dose[j][m]).any() else np.nan})
            t["low_individuals"] = ",".join(np.array(ind)[use][L[x] == 1])
            T.append(t)
    T = pd.DataFrame(T)
    T.attrs["orderings"] = max(ways)                                                      # of the region with the most
    if len(T):
        n = T[T.low > 0].groupby(["region", "low_individuals"]).copy_id.transform("size")
        T["same_low_set"] = n.reindex(T.index).fillna(0).astype(int)
        for k in ("low", *SHARES):
            T.insert(T.columns.get_loc("P_" + k) + 1, "q_" + k, bh(T["P_" + k]))
    return T, pd.DataFrame(G)


def _Copy(g):
    """a generator that starts where g stands: the two values of a copy see the same permutations"""
    import copy
    return copy.deepcopy(g)


def groups(T, fdr):
    out = []
    for k in ("low", *SHARES):
        for g, x in T.groupby("group"):
            t = x[x["state_" + k] == TESTED]
            h = t[t["q_" + k] < fdr]
            out.append(dict(value=k, group=g, copies=len(x), tested=len(t), q_below_fdr=len(h), share=len(h) / len(t) if len(t) else np.nan, regions=h.region.nunique(), different_low_sets=len(h[["region", "low_individuals"]].drop_duplicates()) if k == "low" else ""))
    return pd.DataFrame(out)


def _add(sub, report_args):
    p = sub.add_parser("class-state-test", help="does the low state or the share of found words of a copy follow the class of the individuals in its region (for example the karyotype of an inversion)? Permutation within full-sib families")
    for n, h in (("copies", "copy_id, contig, start0, end [, readable, group]"), ("regions", "region, contig, start0, end"), ("members", "region, individual, class"), ("cells", "copy_id, individual, share_found, dosage [, state]"), ("families", "individual, family")):
        p.add_argument("--" + n, required=True, help="table " + h)
    p.add_argument("--scores", help="numbers of the classes when they are words, e.g. standard=0,mixed=1,inverted=2")
    p.add_argument("--min-found", dest="min_found", type=float, default=0.2)
    p.add_argument("--low-dosage", dest="low_dosage", type=float, default=0.35)
    p.add_argument("--min-copies", dest="min_copies", type=int, default=5, help="readable copies in a region")
    p.add_argument("--min-individuals", dest="min_individuals", type=int, default=10, help="individuals with a class and a family")
    p.add_argument("--permutations", type=int, default=9999)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--fdr", type=float, default=0.05, help="limit of q in the summary")
    p.add_argument("--out", required=True)


def cmd(a):
    if not 0 < a.min_found <= 1 or not 0 < a.low_dosage < float("inf"):
        sys.exit("--min-found must lie between 0 and 1, --low-dosage above 0")
    if a.permutations < 99 or a.seed < 0 or a.min_copies < 1 or a.min_individuals < 2 or not 0 < a.fdr < 1:
        sys.exit("--permutations 99 or more, --seed 0 or more, --min-copies 1 or more, --min-individuals 2 or more, --fdr between 0 and 1")
    C, R, M, X, F = load(a)
    T, G = run_tests(C, R, M, X, F, a.permutations, a.seed, a.min_copies, a.min_individuals)
    files = dict(copies=a.copies, regions=a.regions, members=a.members, cells=a.cells, families=a.families)
    run = Run("class-state-test", a.out, files, {k: v for k, v in vars(a).items() if k not in ("out", "mcmd", "cmd", *files)}, EXPERIMENTAL)
    n, m, w = (int((T["state_" + k] == TESTED).sum()) if len(T) else 0 for k in ("low", *SHARES))
    inside = np.zeros(len(C), bool)
    for r in R.itertuples():
        inside |= ((C.contig == r.contig) & (C.start0 >= r.start0) & (C.end <= r.end)).values
    run.extra = [f"# smallest P possible {1 / (a.permutations + 1):.3g}; q_low over {n} tests, q_share over {m} tests, q_share_alone over {w} tests, each one correction over all regions",
                 "# not tested = no answer, not `no difference`; low = a missing or a diverged copy",
                 f"# copies that are not readable: {int((~C.readable).sum())}; readable copies in no region: {int((C.readable & ~inside).sum())}",
                 "# a small P_share says that sequences differ between the classes, as they do in single-copy genes of the region: compare the groups. It also becomes small for an unchanged copy when many other copies of the region change: compare P_share_alone"]
    for k, tests in zip(("low", *SHARES), (n, m, w)):
        run.warn_draws(a.permutations, tests, T.attrs["orderings"], alpha=a.fdr * STRICT, what="q_" + k)
    run.write(G, "REGIONS.tsv")
    if not len(T):                                                                        # an older table in the folder must not stand for this run
        for name in ("TESTS.tsv", "GROUPS.tsv"):
            run.write(pd.DataFrame(columns=["region", "copy_id"] if name == "TESTS.tsv" else ["value", "group"]), name, ["# no region was tested"])
    else:
        S = groups(T, a.fdr)
        run.write(T.sort_values(["P_low", "P_share", "region", "copy_id"], na_position="last"), "TESTS.tsv")
        run.write(S, "GROUPS.tsv")
        print(S.to_string(index=False))
        print(f"low state: {n} tests, {int((T.informative == 'no').sum())} of them without information (P = 1), {int((T.q_low < a.fdr).sum())} with q < {a.fdr:g}")
    run.close()
    print(f"regions: {int((G.state == TESTED).sum())} of {len(G)} tested")


ports.register("class-state-test", _add, cmd)
