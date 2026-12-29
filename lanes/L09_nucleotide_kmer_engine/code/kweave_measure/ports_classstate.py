"""`measure class-state-page`: which copies are low in which class of individuals (port of Extended Data Fig. 3 of MS2B, 29 Dec 2026).

states    one row per copy; one square per individual, grouped by its class in the region of the copy (for example the karyotype of an inversion)
coverage  optional first panel: one square per unit (for example a gene cluster), rows and columns are two classifications of the units
Drawing and counting only; the state of a cell follows the rule of `copy-matrix-page`. q values are given, never computed.

SPEC (JSON; paths relative to the spec)
  classes     [{key, text, colour}], 2 to 4, in drawing order
  copies      TSV: copy_id, cluster, contig, start0, end, region [, label, id, family, cluster_text, listed (yes / no), readable (yes / no), q]
              listed = no: the copy is only a tick on the map of its region
  regions     TSV: region, contig, start0, end, contig_length [, text]
  members     TSV: region, individual, class. An individual without a row or with an empty class in a region is left out there and counted
  cells       TSV: copy_id, individual, share_found, dosage [, state]
  min_found, low_dosage   limits of the rule (0.2, 0.35)
  coverage    {title, note, table, rows [{key, text, mark}], columns [{key, text, colour, counted}], unit_word, counted_text, part_text, sum_text}
              table TSV: row, column, units [, copies, part, whole, sum]; every row x column must be there, 0 is written as 0
  titles {coverage, states}, individual_word, individuals_word, class_word, listed_word
n of a class = individuals with a measured cell (found, low or unclear). Not measured is drawn as an open square and is not in n.
Low is a missing or a diverged copy: the page cannot tell which. Coordinates 0-based half-open."""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pandas as pd

from . import ports
from .ports_copymatrix import LOW, STATES, number, rule, yes
from .ports_lowcall import _need, _tsv
from .wordpage import GREY, INK, LINE, Page

PICK, MARK, HIGH = "#d81b60", "#8b979f", 247.0
MEASURED = ("found", "low", "unclear")


def pale(c, f=.24):
    from matplotlib.colors import to_hex, to_rgb
    return to_hex([1 - f * (1 - x) for x in to_rgb(c)])


def squares(p, S, ec="none", lw=0):
    """[(x, y, size, colour)] as one drawing object: thousands of single squares are slow"""
    from matplotlib.collections import PolyCollection
    if S:
        p.ax.add_collection(PolyCollection([[(x, y), (x + a, y), (x + a, y + a), (x, y + a)] for x, y, a, _ in S], facecolors=[c for *_, c in S], edgecolors=ec, linewidths=lw, zorder=2), autolim=False)


def two_lines(p, x, y, s, room, **k):
    """a text in one line, or in two when it is wider than its room"""
    t = p.text(x, y, s, **k)
    if p.width(t) <= room or " " not in s:
        t.set_text("")
        return p.fit(x, y, s, room, **k)
    t.set_text("")
    w = s.split(" ")
    i = min(range(1, len(w)), key=lambda i: max(len(" ".join(w[:i])), len(" ".join(w[i:]))))
    for d, part in ((-1.15, w[:i]), (1.15, w[i:])):
        p.fit(x, y + d, " ".join(part), room, **k)


def flag(v, what):
    """yes / no of the spec: true, false, yes, no, 1, 0"""
    t = str("" if v is None else v).strip().lower()
    if t not in ("", "yes", "no", "true", "false", "1", "0"):
        sys.exit(f"spec: {what}: yes or no expected, not {v}")
    return t in ("yes", "true", "1")


def limit(S, k, default):
    try:
        v = float(S.get(k, default))
    except (TypeError, ValueError):
        v = math.nan
    if not math.isfinite(v):
        sys.exit(f"spec: {k} is not a number: {S.get(k)}")
    return v


def keyed(rows, what, need):
    from matplotlib.colors import is_color_like, to_hex
    if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
        sys.exit(f"spec: {what} is missing or is no list of entries")
    for r in rows:
        if r.get("key") is not None:
            r["key"] = str(r["key"])
        for k in need:
            if r.get(k) in (None, ""):
                sys.exit(f"spec: an entry of {what} has no {k}")
        if "colour" in need and not is_color_like(r["colour"]):
            sys.exit(f"spec: {what} {r['key']}: {r['colour']} is not a colour")
    if len({r["key"] for r in rows}) != len(rows):
        sys.exit(f"spec: a key of {what} stands twice")
    if "colour" in need and len({to_hex(r["colour"]) for r in rows} | {"#ffffff"}) <= len(rows):
        sys.exit(f"spec: {what}: every entry needs a colour of its own, and white cannot be seen")
    return rows


def once(d, k, what):
    if d.duplicated(k).any():
        sys.exit(f"{what}: {' / '.join(map(str, d.loc[d.duplicated(k), k].iloc[0]))} occurs twice")


def span(d, what):
    for x in ("start0", "end"):
        d[x] = number(d[x], f"{what} {x}")
    if d[["start0", "end"]].isna().any().any() or (d.end <= d.start0).any():
        sys.exit(f"{what}: start0 must lie before end")


def load_states(S, rd):
    CL = keyed(S.get("classes"), "classes", ("key", "text", "colour"))
    if not 2 <= len(CL) <= 4:
        sys.exit(f"spec: 2 to 4 classes, given {len(CL)}")
    mf, ld = limit(S, "min_found", .2), limit(S, "low_dosage", .35)
    if not 0 < mf <= 1 or ld <= 0:
        sys.exit("spec: min_found must lie between 0 and 1, low_dosage above 0")
    C, R, M, P = (rd(S.get(k), k) for k in ("copies", "regions", "members", "cells"))
    _need(C, ["copy_id", "cluster", "contig", "start0", "end", "region"], "copies")
    _need(R, ["region", "contig", "start0", "end", "contig_length"], "regions")
    _need(M, ["region", "individual", "class"], "members")
    _need(P, ["copy_id", "individual", "share_found", "dosage"], "cells")
    for d, k, n in ((C, ["copy_id"], "copies"), (R, ["region"], "regions"), (M, ["region", "individual"], "members"), (P, ["copy_id", "individual"], "cells")):
        once(d, k, n)
    span(C, "copies")
    span(R, "regions")
    R["contig_length"] = number(R.contig_length, "regions contig_length")
    if (R.contig_length.isna() | (R.end > R.contig_length)).any():
        sys.exit("regions: a region ends behind its contig, or contig_length is empty")
    R = R.set_index("region")
    if set(C.region) - set(R.index):
        sys.exit(f"copies: region {sorted(set(C.region) - set(R.index))[0]} is not in regions")
    bad = [c for c, g, r in zip(C.copy_id, C.contig, C.region) if g != R.contig[r]]
    if bad:
        sys.exit(f"copies: {bad[0]} lies on another contig than its region")
    if C.groupby("cluster").region.nunique().max() > 1:
        sys.exit("copies: a cluster stands in two regions")
    M = M[M["class"] != ""]
    if set(M["class"]) - {c["key"] for c in CL}:
        sys.exit(f"members: class {sorted(set(M['class']) - {c['key'] for c in CL})[0]} is not in the spec")
    C["listed"] = [x is not False for x in yes(C.listed, "copies listed")] if "listed" in C else True
    out = [c for c, a, b, r in zip(C.copy_id, C.start0, C.end, C.region) if c in set(C.copy_id[C.listed]) and (b <= R.start0[r] or a >= R.end[r])]
    if out:
        sys.exit(f"copies: {out[0]} lies outside its region")
    C["readable"] = [x is not False for x in yes(C.readable, "copies readable")] if "readable" in C else True
    for k, v in (("label", C.copy_id), ("id", ""), ("family", C.cluster), ("cluster_text", "")):
        C[k] = C[k].where(C[k] != "", v) if k in C else v
    C["q"] = number(C.q, "copies q") if "q" in C else np.nan
    if (C.q > 1).any():
        sys.exit("copies q: a q value cannot be above 1")
    L = C[C.listed]
    if not len(L):
        sys.exit("copies: no copy is listed")
    if set(L.region) - set(M.region):
        sys.exit(f"members: no individual for region {sorted(set(L.region) - set(M.region))[0]}")
    once(L, ["copy_id"], "copies")
    told = {"cells of a copy that is not in copies": int((~P.copy_id.isin(C.copy_id)).sum()), "clusters without a listed copy, not drawn": int((~C.groupby("cluster").listed.any()).sum()),
            "regions without a listed copy, not drawn": len(set(R.index) - set(L.region)),
            "copies outside their region, not on its map": sum(b <= R.start0[r] or a >= R.end[r] for a, b, r in zip(C.start0, C.end, C.region))}
    P = P[P.copy_id.isin(L.copy_id)].copy()
    P["share_found"], P["dosage"] = number(P.share_found, "cells share_found"), number(P.dosage, "cells dosage")
    if (P.share_found > 1).any():
        sys.exit("cells share_found: a share cannot be above 1")
    D = L[["copy_id", "region", "readable"]].merge(M, on="region").merge(P, on=["copy_id", "individual"], how="left")
    D["state"] = rule(D.readable, D.share_found, D.dosage, mf, ld, D.state if "state" in D else None, "cells")
    # individuals with a cell but without a class in that region
    seen = set(zip(D.copy_id, D.individual))
    left = sum((c, i) not in seen for c, i in zip(P.copy_id, P.individual))
    n = [dict(copy_id=c, **{"class": k["key"]}, low=int((g.state == "low").sum()), measured=int(g.state.isin(MEASURED).sum()), not_measured=int((~g.state.isin(MEASURED)).sum()))
         for c in L.copy_id for k in CL for g in (D[(D.copy_id == c) & (D["class"] == k["key"])],)]
    N = pd.DataFrame(n)
    N["share_low"] = np.where(N.measured > 0, N.low / N.measured.where(N.measured > 0), np.nan)
    return CL, C, R, D, N, left, told


def load_coverage(V, rd):
    RW, CO = keyed(V.get("rows"), "coverage rows", ("key", "text")), keyed(V.get("columns"), "coverage columns", ("key", "text", "colour"))
    if len(CO) > 4:
        sys.exit("spec: up to 4 coverage columns")
    T = rd(V.get("table"), "coverage table")
    _need(T, ["row", "column", "units"], "coverage table")
    once(T, ["row", "column"], "coverage table")
    for c in ("units", "copies", "part", "whole", "sum"):
        if c in T:
            T[c] = number(T[c], "coverage " + c)
            if (T[c].dropna() % 1 != 0).any():
                sys.exit(f"coverage {c}: whole numbers expected")
    T = T.set_index(["row", "column"])
    want = [(r["key"], c["key"]) for r in RW for c in CO]
    miss, more = [k for k in want if k not in T.index or np.isnan(T.units[k])], [k for k in T.index if k not in want]
    if miss or more:
        sys.exit(f"coverage table: {' / '.join((miss or more)[0])} " + ("has no number of units; write 0 when there is none" if miss else "is not in the spec"))
    if ("part" in T) != ("whole" in T) or "part" in T and (T.part > T.whole).any():
        sys.exit("coverage: part and whole belong together, and part cannot be above whole")
    if "part" in T and (T.part.isna() != T.whole.isna()).any():
        sys.exit("coverage: part or whole is empty where the other one is given; write 0 when it is 0")
    return RW, CO, T


def draw_coverage(p, V, RW, CO, T, y0, letter):
    """-> y below"""
    word = V.get("unit_word") or "units"
    tot = int(T.units.sum())
    if not tot:
        sys.exit("coverage: no unit")
    cnt, mk = [c["key"] for c in CO if flag(c.get("counted"), "counted")], [r for r in RW if flag(r.get("mark"), "mark")]
    read = []
    if len(mk) > 1:
        sys.exit("spec: only one coverage row can be marked: one sentence stands above the panel")
    for r in mk:
        n = int(sum(T.units[r["key"], c["key"]] for c in CO))
        k = int(sum(T.units[r["key"], c] for c in cnt))
        if cnt and n:
            read = [f"{k:,} of {n:,} {word} with \u201c{r['text']}\u201d are {V.get('counted_text') or 'counted'}."]
            p.add(letter, r["text"], V.get("counted_text") or "counted", f"{k}/{n}", "coverage")
    p.head(1, y0, letter, V.get("title") or f"Two classifications of the {word}", V.get("note") or f"one square, one of {tot:,} {word}", read[0] if read else "", 180)
    bars, sums = "part" in T, "sum" in T
    XL, XR = 48.0, 182.0 - (20 if bars else 0) - (20 if sums else 0)
    # one square size for the page: the widest columns of squares must fit side by side
    deep = 4
    while True:
        cols = [max(1, math.ceil(max(T.units[r["key"], c["key"]] for r in RW) / deep)) for c in CO]
        pitch = 1.42
        while pitch >= .5 and sum(max(n * pitch, 14.0) + 3.0 for n in cols) > XR + 3 - XL:
            pitch -= .02
        if pitch >= .75 or deep >= 12:
            break
        deep += 1
    if pitch < .5:
        sys.exit(f"coverage: {tot:,} {word} are too many for one square each")
    x, X = XL, []
    for n in cols:
        X.append(x)
        x += max(n * pitch, 14.0) + 3.0
    y = y0 + 11.4
    p.text(XL - 4.5, y, word, z=5.8, ha="right", fontweight="bold")
    for i, (c, v) in enumerate(zip(CO, X)):
        two_lines(p, v, y, c["text"], (X[i + 1] if i + 1 < len(X) else XR) - v - 1, z=5.8, fontweight="bold")
    xb, xs = XR + 2, XR + (22 if bars else 2)
    if bars:
        two_lines(p, xb, y, V.get("part_text") or "part / whole", 18, z=5.8, fontweight="bold")
    if sums:
        two_lines(p, xs, y, V.get("sum_text") or "sum", 182.5 - xs, z=5.8, fontweight="bold")
    total = lambda k: np.nan_to_num(max((T[k].loc[r["key"]].sum() for r in RW if T[k].loc[r["key"]].notna().all()), default=0))
    big, top = total("whole") if bars else 0, total("sum") if sums else 0
    y += 2.6
    sq = []
    for r in RW:
        g = [int(T.units[r["key"], c["key"]]) for c in CO]
        lines = max(1, min(deep, max(g)))
        h, b = 3.0 + lines * pitch, "bold" if r in mk else "normal"
        ym = y + 1.6 + (h - 1.6) / 2 if max(g) else y + 1.4
        two_lines(p, XL - 12.5 - 34, ym, r["text"], 34, z=5.8, fontweight=b)
        p.text(XL - 4.5, ym, f"{sum(g):,}", z=6, ha="right", fontweight="bold")
        p.add(letter, r["text"], word, sum(g), "coverage")
        for n, c, v in zip(g, CO, X):
            t = p.text(v, y + 1.2, f"{n:,}", INK if n else GREY, 6, fontweight="bold" if n else "normal")
            p.add(letter, f"{r['text']} | {c['text']}", word, n, "coverage")
            if n and "copies" in T and not np.isnan(T.copies[r["key"], c["key"]]):
                k = int(T.copies[r["key"], c["key"]])
                p.text(v + p.width(t) + .8, y + 1.2, f"{k:,} cop{'y' if k == 1 else 'ies'}", GREY, 5.5)
                p.add(letter, f"{r['text']} | {c['text']}", "copies", k, "coverage")
            for i in range(n):
                sq.append((v + (i // deep) * pitch, y + 2.7 + (i % deep) * pitch, pitch * .88, c["colour"]))
        if bars:
            none = T.whole.loc[r["key"]].isna().any()                                          # a value is missing: no total, a dash, never 0
            a, w = (0 if none else int(T[k].loc[r["key"]].sum()) for k in ("part", "whole"))
            z = 9.0 / big if big else 0
            p.rect(xb, ym - 1.3, w * z, 2.6, pale(CO[-1]["colour"]), zorder=2)
            p.rect(xb, ym - 1.3, a * z, 2.6, CO[-1]["colour"], zorder=3)
            p.text(xb + w * z + .7, ym, "\u2013" if none else f"{a:,}/{w:,}" if w else "0", INK if w else GREY, 5.5)
            p.add(letter, r["text"], V.get("part_text") or "part / whole", "" if none else f"{a}/{w}", "coverage")
        if sums:
            none = T["sum"].loc[r["key"]].isna().any()
            a = 0 if none else int(T["sum"].loc[r["key"]].sum())
            p.rect(xs, ym - 1.3, 9.0 * a / top if top else 0, 2.6, "#4f7fb5", zorder=2)
            p.text(xs + (9.0 * a / top if top else 0) + .7, ym, "\u2013" if none else f"{a:,}", INK if a else GREY, 5.5)
            p.add(letter, r["text"], V.get("sum_text") or "sum", "" if none else a, "coverage")
        y += h + 1.5
    squares(p, sq)
    p.line([XL - 14, XR - 2], [y - .5] * 2, LINE, .4)
    p.text(XL - 46.5, y + 1.6, f"all {word}", GREY, 5.8)
    p.text(XL - 4.5, y + 1.6, f"{tot:,}", z=6, ha="right", fontweight="bold")
    for c, v in zip(CO, X):
        n = int(sum(T.units[r["key"], c["key"]] for r in RW))
        p.text(v, y + 1.6, f"{n:,}", z=6, fontweight="bold")
        p.add(letter, f"all | {c['text']}", word, n, "coverage")
    return y + 7.5


def draw_states(p, S, CL, C, R, D, N, y0, letter):
    L = C[C.listed]
    one, many, cw = S.get("individual_word") or "individual", S.get("individuals_word") or "individuals", S.get("class_word") or "class"
    K = [c["key"] for c in CL]
    Q = {c: N[N.copy_id == c].set_index("class") for c in L.copy_id}
    # in which class is a copy low most often? only one class with the highest share counts
    lead, judged = {}, [c for c in L.copy_id if (Q[c].measured > 0).all()]                      # a class without a measured individual cannot be compared
    for c in L.copy_id:
        if c not in judged:
            lead[c] = None
            continue
        s = Q[c].share_low
        m = s.max()
        lead[c] = s.idxmax() if m > 0 and (s == m).sum() == 1 else None
    cnt = {k: sum(v == k for v in lead.values()) for k in K}
    best = sorted((k for k in K if cnt[k]), key=lambda k: -cnt[k])
    tx = {c["key"]: c["text"] for c in CL}
    col = {c["key"]: c["colour"] for c in CL}
    read = "Low most often in: " + ", ".join(f"{tx[k]} ({cnt[k]} of {len(judged)} cop{'y' if len(judged) == 1 else 'ies'})" for k in best) + "." if best else "No copy is low more often in one class." if judged else f"No copy was measured in every {cw}."
    if judged and len(judged) < len(L):
        read += f" Not judged: {len(L) - len(judged)} without a measured {one} in some {cw}."
    ti = (S.get("titles") or {}).get("states") or f"Low copies by {cw}"
    p.head(1, y0, letter, ti, f"one square, one {one}; full colour, the copy is low in it; pale, not low" + ("; open, not measured or not readable" if (N.not_measured > 0).any() else ""), read, 180)
    p.add(letter, "all copies", "low most often in one class", "; ".join(f"{tx[k]} {cnt[k]}" for k in best), "cells")
    xr, wr, xl, x0, xs, ws, xq = 34.5, 27.0, 64.0, 96.0, 163.0, 11.5, 182.3
    hasq = L.q.notna().any()
    if not hasq:
        xs, ws = 165.0, 16.0
    # one square size: the largest number of individuals of each class
    nmax = [int((N[N["class"] == k].measured + N[N["class"] == k].not_measured).max()) for k in K]
    lead_w = 8.0
    for deep in range(3, 8):
        ps = 3.3 / deep
        wc = [max(math.ceil(n / deep) * ps, 6.0) for n in nmax]
        if sum(wc) + lead_w * len(K) + 1.5 * (len(K) - 1) <= xs - x0 - 1.5:
            break
    else:
        sys.exit(f"states: {sum(nmax)} {many} are too many for one square each")
    X, x = [], x0
    for w in wc:
        X.append(x)
        x += w + lead_w + 1.5
    y = y0 + 11.0
    rt = S.get("region_word") or "region"
    for v, s, k in ((1, f"{rt}, family", "left"), (xr, f"copies on the {rt}", "left"), (xl, "copy, id", "left"), (xs + ws / 2, "share low", "center")):
        p.text(v, y, s, GREY, 5.8, ha=k)
    if hasq:
        p.text(xq, y, "q", GREY, 5.8, ha="right", style="italic")
    for c, v, w in zip(CL, X, wc):
        p.fit(v + lead_w - .6, y, c["text"], w + 6, z=6, fontweight="bold", c=c["colour"])
    y += 2.4
    top, rp, sq, op = y, 4.4, [], []
    for gi, (cl, g) in enumerate(L.groupby("cluster", sort=False)):
        g = g.sort_values(["start0", "end"], kind="stable")
        r, h = R.loc[g.region.iloc[0]], max(9.0, rp * len(g))
        yc = y + h / 2
        if gi:
            p.line([1, xq], [y - .8] * 2, LINE, .4)
        t = p.fit(1, yc - 1.45, r["text"] if "text" in R and r["text"] else g.region.iloc[0], 12, z=6, fontweight="bold")
        a = max(5.5, p.width(t) + 1.5)
        p.fit(1 + a, yc - 1.45, g.family.iloc[0], 32 - a, z=6, fontweight="bold")
        p.fit(1 + a, yc + 1.4, g.cluster_text.iloc[0] or f"{r.contig} {g.start0.min() / 1e6:.2f} Mb", 32 - a, GREY, 5.5)
        U, Z = (lambda v: xr + wr * v / r.contig_length), (lambda v: xr + wr * (min(max(v, r.start0), r.end) - r.start0) / (r.end - r.start0))
        y1, y2 = yc - 2.9, yc + .35
        p.line([xr, xr + wr], [y1, y1], "#9aa5ae", 1.0)
        p.rect(U(r.start0), y1 - .65, max(U(r.end) - U(r.start0), .3), 1.3, INK, zorder=3)
        p.line([U(r.start0), xr], [y1 + .65, y2 - 1.0], LINE, .4)
        p.line([U(r.end), xr + wr], [y1 + .65, y2 - 1.0], LINE, .4)
        p.line([xr, xr + wr], [y2, y2], INK, .5)
        for q in C[(C.region == g.region.iloc[0]) & (C.cluster == cl)].itertuples():
            if q.end <= r.start0 or q.start0 >= r.end:
                continue                                                               # a copy of the cluster outside the region has no place on this map
            v, k = Z((q.start0 + q.end) / 2), 1.15 if q.listed else .75
            p.line([v, v], [y2 - k, y2 + k], PICK if q.listed else MARK, .9 if q.listed else .45, zorder=5 if q.listed else 4)
            p.add(letter, q.copy_id, "middle of the copy (bp)" + (", listed" if q.listed else ""), int((q.start0 + q.end) // 2), "copies")
        p.text(xr, y2 + 2.35, f"{r.start0 / 1e6:.2f}", GREY, 5.5)
        p.text(xr + wr, y2 + 2.35, f"{r.end / 1e6:.2f} Mb", GREY, 5.5, ha="right")
        for i, c in enumerate(g.itertuples()):
            ym = yc - rp * len(g) / 2 + rp * (i + .5)
            t = p.fit(xl, ym, c.label, 17 if c.id else 31, z=5.8)
            if c.id:
                p.fit(xl + 18, ym, c.id, 14, GREY, 5.5)
            q, pts = Q[c.copy_id], []
            for k, v, w in zip(K, X, wc):
                n, m, o = int(q.low[k]), int(q.measured[k]), int(q.not_measured[k])
                p.text(v + lead_w - 1, ym, f"{n}/{m}" if m else "\u2013", INK if m else GREY, 5.8, ha="right", fontweight="bold" if m and n / m > .5 else "normal")
                p.add(letter, c.copy_id, f"low / measured {many}, {tx[k]}", f"{n}/{m}", "cells")
                for e in range(m + o):
                    a, b = v + lead_w + (e // deep) * ps, ym - deep * ps / 2 + (e % deep) * ps
                    if e < m:
                        sq.append((a, b, ps * .86, col[k] if e < n else pale(col[k])))
                    else:
                        op.append((a + .05, b + .05, ps * .76, "white"))
                if m:
                    pts.append((n / m, k))
            p.line([xs, xs + ws], [ym, ym], "#e1e6e9", .4, zorder=1)
            if pts:
                p.line([xs + ws * min(pts)[0], xs + ws * max(pts)[0]], [ym, ym], "#9aa5ae", .6, zorder=2)
            for s, k in pts:                                                           # classes at the same share: points one above the other
                e = [b for a, b in pts if abs(a - s) * ws < .7]
                p.ax.scatter([xs + ws * s], [ym + (e.index(k) - (len(e) - 1) / 2) * 1.1], s=8, color=col[k], ec="white", lw=.25, zorder=4)
            if not np.isnan(c.q):
                p.text(xq, ym, f"{c.q:.3f}" if c.q >= .001 else "< 0.001", z=5.8, ha="right")
                p.add(letter, c.copy_id, "q (given)", c.q, "copies")
        y += h + 1.6
    squares(p, sq)
    squares(p, op, "#9aa5ae", .3)
    yb = y - .6
    for v in (0, .5, 1):
        p.line([xs + ws * v] * 2, [top, yb], "#d5dbdf", .4, zorder=0)
        p.text(xs + ws * v, yb + 1.9, f"{100 * v:.0f}" + ("%" if v == 1 else ""), GREY, 5.5, ha="center")
    p.line([xs, xs + ws], [yb, yb], INK, .5)
    p.line([xr + 1] * 2, [yb + .8, yb + 3.0], PICK, .9)
    t = p.text(xr + 2, yb + 1.9, S.get("listed_word") or "listed copy", z=5.6)
    if (~C.listed).any():
        a = xr + 4.5 + p.width(t)
        p.line([a, a], [yb + 1.2, yb + 2.6], MARK, .5)
        p.text(a + 1, yb + 1.9, "other copy of the cluster", z=5.6)
    return yb + 4.5


def _add(sub, report_args):
    p = sub.add_parser("class-state-page", help="figure page: which copies are low in which class of individuals (for example the karyotype of an inversion), and optionally two classifications of units as squares")
    p.add_argument("--spec", required=True, help="page spec (JSON); table paths relative to the spec")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--out", required=True, help="output base path (no extension)")


def cmd(a):
    base = os.path.dirname(os.path.abspath(a.spec))
    try:
        with open(a.spec, encoding="utf-8-sig") as fh:
            S = json.load(fh)
    except (OSError, ValueError) as e:
        sys.exit(f"spec: cannot be read ({e})")
    if not isinstance(S, dict) or not isinstance(S.get("coverage") or {}, dict) or not isinstance(S.get("titles") or {}, dict):
        sys.exit("spec: not a set of fields")

    def rd(f, what):
        if not f or not os.path.isfile(os.path.join(base, f)):
            sys.exit(f"spec: table {what} is not there: {f}")
        return _tsv(os.path.join(base, f), dtype=str, keep_default_na=False)
    V = S.get("coverage")
    st = load_states(S, rd) if S.get("copies") else None
    cv = load_coverage(V, rd) if V else None
    if not st and not cv:
        sys.exit("spec: neither copies nor coverage")
    p, y, letters = Page(), 4.0, iter("AB")
    if cv:
        y = draw_coverage(p, dict(V, title=V.get("title") or (S.get("titles") or {}).get("coverage")), *cv, y, next(letters))
    if st:
        y = draw_states(p, S, *st[:5], y, next(letters))
    if y > HIGH:
        sys.exit(f"the page would be {y:.0f} mm high, limit {HIGH:.0f}: list fewer copies")
    p.size(y)
    bad = p.problems()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    for x in ("png", "pdf"):
        p.fig.savefig(f"{a.out}.{x}", dpi=a.dpi)
    p.plt.close(p.fig)
    w = lambda d, n: d.to_csv(a.out + n, sep="\t", index=False, lineterminator="\n")
    w(pd.DataFrame(p.v, columns=["panel", "item", "quantity", "value", "source"]), "_VALUES.tsv")
    m = "written %s.png, .pdf, _VALUES.tsv, _AUDIT.tsv" % a.out
    told = []
    if cv:
        for k in ("whole", "sum"):
            if k in cv[2]:
                e = cv[2][k].isna().groupby(level=0).any()
                told += [("coverage: a value of %s is empty, no total of the row" % ("part and whole" if k == "whole" else k), r, 1) for r in e.index[e]]
    if st:
        D, N, left = st[3], st[4], st[5]
        w(D[["copy_id", "region", "individual", "class", "share_found", "dosage", "state"]].round(6), "_CELLS.tsv")
        w(N.round(6), "_CLASSES.tsv")
        told += [("cells of individuals without a class, not used", "", left)] if left else []
        told += [(k, "", v) for k, v in st[6].items() if v]
        s = D.state.value_counts()
        m += f", _CELLS.tsv, _CLASSES.tsv; {N.copy_id.nunique()} copies, " + ", ".join(f"{k} {s[k]:,}" for k in STATES if k in s) + (f"; {left:,} cells of individuals without a class not used" if left else "") + "".join(f"; {v:,} {k}" for k, v in st[6].items() if v)
    told += [("text problem: " + str(b[0]), " | ".join(map(str, b[1:])), 1) for b in bad]
    w(pd.DataFrame(told, columns=["check", "item", "value"]), "_AUDIT.tsv")
    print(m + f"; text problems {len(bad)}")
    for b in bad[:10]:
        print("  text", *b, sep=" | ")


ports.register("class-state-page", _add, cmd)
