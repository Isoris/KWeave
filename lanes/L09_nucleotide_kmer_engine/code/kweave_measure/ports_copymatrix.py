"""`measure copy-matrix-page`: every copy of one gene cluster in every individual (port of Extended Data Fig. 1 of MS2B, 29 Dec 2026).

A the copies at their true positions, their marker words, yes / no rows; B individuals x copies, dosage and low calls; C share of the marker words found.
Drawing and one rule only. State of a cell, when --cells has no column `state`:
  unreadable    the copy is not readable (column `readable` of --copies)
  found         share found >= --min-found
  low           share found < --min-found and dosage < --low-dosage
  unclear       share found < --min-found, dosage not low
  not measured  no row or no share for this copy and individual, or few words found and no dosage. Never drawn or written as 0;
                an individual or a copy without a measured cell has no count, and stands in no denominator.
Low is a missing or a diverged copy: the page cannot tell which. Dosage is not copy number."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from . import ports
from .ports_lowcall import _need, _tsv
from .wordpage import GREY, INK, LINE, Page

BLUE_AT, BLUE = [.25, .5, 1, 1.5, 2], ["#cfe1f2", "#94c0e2", "#3f86c4", "#1c5796", "#0c2d57"]
LOW, UNCLEAR, BAR, YES, DARK = "#f28e1c", "#8e5bb5", "#8d9aa2", "#2a9d8f", "#b85a00"
GROUPS = ["#5b4a8a", "#2f5d8a", "#6f8f4e", "#b9882a", "#b5563c", "#a65a82", "#3d7f86", "#7a6a58"]
STATES = ["found", "low", "unclear", "unreadable", "not measured"]
MOST_COPIES, MOST_ROWS = 60, 150


def blue(d):
    from matplotlib.colors import to_hex, to_rgb
    c = np.array([to_rgb(x) for x in BLUE])
    return to_hex([float(np.interp(d, BLUE_AT, c[:, i])) for i in range(3)])


def yes(s, what):
    """yes / no column -> True, False, None (empty); anything else is refused"""
    m = {"yes": True, "no": False, "true": True, "false": False, "1": True, "0": False, "": None}
    bad = sorted({x for x in s if str(x).strip().lower() not in m})
    if bad:
        sys.exit(f"{what}: yes or no expected, not {bad[0]}")
    return [m[str(x).strip().lower()] for x in s]


def number(s, what):
    v = pd.to_numeric(s.replace("", np.nan), errors="coerce")
    if (v.isna() & (s != "")).any():
        sys.exit(f"{what}: not a number: {s[v.isna() & (s != '')].iloc[0]}")
    if np.isinf(v).any() or (v < 0).any():
        sys.exit(f"{what}: numbers from 0 on expected")
    return v.astype(float)


def rule(readable, share, dosage, min_found, low_dosage, given=None, what="--cells"):
    """state of each cell from the two limits, or as given; a cell without a value is `not measured`, never low"""
    ok = pd.Series(readable).astype(bool)
    if given is not None:
        s = pd.Series(given).fillna("").replace("", "not measured")
        bad = sorted(set(s) - set(STATES))
        if bad:
            sys.exit(f"{what} state: {bad[0]} is none of {', '.join(STATES)}")
        return np.where(~ok, "unreadable", s)
    return np.select([~ok, share.isna(), share >= min_found, dosage < low_dosage, dosage.notna()], ["unreadable", "not measured", "found", "low", "unclear"], "not measured")


def load(a):
    """-> cells (one row per copy and individual, complete), copies in genomic order, individuals in drawing order"""
    if not 0 < a.min_found <= 1 or not 0 < a.low_dosage < float("inf"):
        sys.exit("--min-found must lie between 0 and 1, --low-dosage above 0")
    C, P, I = (_tsv(p, dtype=str, keep_default_na=False) for p in (a.copies, a.cells, a.individuals))
    _need(C, ["copy_id", "contig", "start0", "end"], "--copies")
    _need(P, ["copy_id", "individual", "share_found", "dosage"], "--cells")
    _need(I, ["individual"], "--individuals")
    for d, k, n in ((C, ["copy_id"], "--copies"), (I, ["individual"], "--individuals"), (P, ["copy_id", "individual"], "--cells")):
        if d.duplicated(k).any():
            sys.exit(f"{n}: {' / '.join(d.loc[d.duplicated(k), k].iloc[0])} occurs twice")
    if C.contig.nunique() != 1:
        sys.exit("--copies: one page shows one cluster, all copies on one contig")
    if not 1 <= len(C) <= MOST_COPIES or not 1 <= len(I) <= MOST_ROWS:
        sys.exit(f"one page holds up to {MOST_COPIES} copies and {MOST_ROWS} individuals, given {len(C)} and {len(I)}; draw a part")
    C["start0"], C["end"] = number(C.start0, "--copies start0"), number(C.end, "--copies end")
    if C[["start0", "end"]].isna().any().any() or (C.end <= C.start0).any():
        sys.exit("--copies: start0 must lie before end")
    C = C.sort_values(["start0", "end"], kind="stable").reset_index(drop=True)
    C["label"] = C["label"] if "label" in C else [str(i + 1) for i in range(len(C))]
    C["readable"] = [x is not False for x in yes(C.readable, "--copies readable")] if "readable" in C else True
    C["words"] = number(C.words, "--copies words") if "words" in C else np.nan
    for x in a.tracks:
        _need(C, [x.partition("=")[0]], "--track")
    other = P[P.copy_id.isin(C.copy_id) & ~P.individual.isin(I.individual)]
    if len(other):
        sys.exit(f"--cells: individual {other.individual.iloc[0]} is not in --individuals")
    left = int((~P.copy_id.isin(C.copy_id)).sum())
    P = P[P.copy_id.isin(C.copy_id)].copy()
    if not len(P):
        sys.exit("--cells: no row of a copy of --copies")
    P["share_found"], P["dosage"] = number(P.share_found, "--cells share_found"), number(P.dosage, "--cells dosage")
    if (P.share_found > 1).any():
        sys.exit("--cells share_found: a share cannot be above 1")
    for x in ("family", "group", "label", "mark"):
        if x not in I:
            I[x] = ""
    I["label"] = np.where(I.label == "", I.individual, I.label)
    I["mark"] = [bool(x) for x in yes(I.mark, "--individuals mark")]
    I["control_share"] = number(I.control_share, "--individuals control_share") if "control_share" in I else np.nan
    n = I.groupby("family").group.nunique()
    if (n[n.index != ""] > 1).any():
        sys.exit(f"--individuals: family {n[(n > 1) & (n.index != '')].index[0]} stands in two groups")
    # groups, then families, in the order of the table; members of a family together
    r = {x: {v: i for i, v in enumerate(dict.fromkeys(I[x]))} for x in ("group", "family")}
    I = I.assign(g=I.group.map(r["group"]), f=I.family.map(r["family"])).sort_values(["g", "f"], kind="stable").reset_index(drop=True)
    X = pd.MultiIndex.from_product([C.copy_id, I.individual], names=["copy_id", "individual"])
    D = P.set_index(["copy_id", "individual"]).reindex(X).reset_index()
    rd = D.copy_id.map(dict(zip(C.copy_id, C.readable))).astype(bool)
    D["state"] = rule(rd, D.share_found, D.dosage, a.min_found, a.low_dosage, D.state if "state" in D else None)
    if ((D.state == "found") & D.dosage.isna()).any():
        sys.exit("--cells: a copy that is found needs a dosage")
    if "kind" not in D:
        D["kind"] = ""
    D["kind"] = np.where(D.state == "low", D.kind.fillna(""), "")
    D["colour"] = ["" if s in ("unreadable", "not measured") else LOW if s == "low" else UNCLEAR if s == "unclear" else blue(d) for s, d in zip(D.state, D.dosage)]
    return D, C, I, left


def hatch(p, x, y, w, h, z=2):
    p.rect(x, y, w, h, "white", ec="#7f8a90", lw=.3, hatch="//////", zorder=z)


def dot(p, x, y, kind, kinds):
    """what the reads of a low copy look like: dark dot, white dot, dash, in the order of --kinds"""
    i = kinds.index(kind) if kind in kinds else -1
    if i == 2:
        p.line([x - .75, x + .75], [y, y], "white", .7, zorder=6)
    elif i >= 0:
        p.ax.plot(x, y, marker="o", ms=2, mfc=[INK, "white"][i], mew=0, zorder=6)


def draw(D, C, I, a):
    p = Page()
    p.plt.rcParams["hatch.linewidth"] = .35
    who, n, X0 = a.individual_word, len(C), 38.5
    M = D[D.state != "not measured"]
    low = D[D.state == "low"]
    nlow = low.groupby("copy_id").individual.nunique().reindex(C.copy_id).fillna(0).astype(int).to_numpy()
    seen = M[M.state != "unreadable"].groupby("copy_id").individual.nunique().reindex(C.copy_id).fillna(0).astype(int).to_numpy()
    flow = low.groupby("individual").copy_id.nunique().reindex(I.individual).fillna(0).astype(int).to_numpy()
    wmeas = I.individual.isin(M[M.state != "unreadable"].individual).to_numpy()              # an individual without a measured cell has no count, not 0
    med = D[D.state.isin(["found", "low", "unclear"])].groupby("individual").dosage.median().reindex(I.individual).to_numpy()
    read = C.readable.to_numpy(bool)
    judged = read & (seen > 0)                                                  # a copy without a measured cell stands in no denominator
    kind = "readable" if (judged == read).all() else "readable and measured"
    lost = int((read & ~judged).sum())
    need = min(12.0, .9 * max(flow.max(), 1)) + 3.5                            # room for the bars of low copies and their number
    CW = min(118 / n, (180.5 - X0 - 3.2 - 7.3 * 1.75 - 2.5 - need) / n, 7.0)
    every = int(np.ceil(2.7 / CW))                                             # copies are labelled one by one, or every 2nd, 3rd ...
    XE, xc = X0 + n * CW, lambda i: X0 + i * CW
    # A ------------------------------------------------------------------------------------------------ the copies
    lo, hi = C.start0.min(), C.end.max()
    name = a.title or f"Copies of the cluster on {C.contig[0]}"
    p.head(1, 3.4, "A", name, f"{n} copies on {C.contig[0]} at their true positions" + (f"; bars, {a.words_word} of each copy" if C.words.notna().any() else ""),
           (f"No readable copy is measured in any {who}." if not judged.any() else f"{int(((nlow > 0) & judged).sum())} of {int(judged.sum())} {kind} copies are low in at least one {who} (orange)." if len(low) else f"No {kind} copy is low in any {who}.") + (f" {lost} readable cop{'y is' if lost == 1 else 'ies are'} not measured." if lost and judged.any() else ""), 181)
    yt = 15.0
    gx = lambda v: X0 + 1 + (v - lo) / (hi - lo) * (XE - X0 - 2)
    p.line([gx(lo), gx(hi)], [yt, yt], INK, .6)
    p.add("A", "cluster", "first and last position (Mb)", f"{lo / 1e6:.2f}; {hi / 1e6:.2f}", "copies")
    p.add("A", "cluster", f"{kind} copies low in at least one {who}; {kind} copies", f"{int(((nlow > 0) & judged).sum())}; {int(judged.sum())}", "cells")
    p.text(X0 - 1, yt, f"{lo / 1e6:.2f} Mb", GREY, 5.8, ha="right")
    p.text(XE + 1, yt, f"{hi / 1e6:.2f} Mb", GREY, 5.8)
    bars = C.words.notna().any()
    HB = 9.2 if bars else 0
    YB = yt + 5.6 + HB + (2.4 if bars else 0)
    top = max(3.0, np.ceil(np.log10(max(C.words.max(), a.min_words, 1)) * 2) / 2) if bars else 0
    lg = lambda v: max(np.log10(max(v, 1)), 0) / top * HB
    for i, r in enumerate(C.itertuples()):
        c, m, x = LOW if nlow[i] else BAR, gx((r.start0 + r.end) / 2), xc(i) + CW / 2
        p.line([m, m], [yt - 1, yt + 1], c, 1.1 if nlow[i] else .7, zorder=4)
        p.line([m, m, x, x], [yt + 1, yt + 1.6, yt + 4.2, yt + 4.8], c, .35)
        if bars and pd.notna(r.words):
            h = lg(r.words)
            (p.rect(xc(i) + CW * .11, YB - h, CW * .78, h, c, zorder=2) if r.readable else hatch(p, xc(i) + CW * .11, YB - h, CW * .78, h))
            p.add("A", r.copy_id, a.words_word, int(r.words), "copies")
            if (nlow[i] or not r.readable) and CW > 3.4:
                p.text(x, YB - h - 1.2, f"{int(r.words):,}", z=5.5, ha="center", zorder=8)
        p.add("A", r.copy_id, "position on the page, label", r.label, "copies")
    if bars:
        p.line([X0 - .3] * 2, [YB, YB - HB])
        for v in [10 ** k for k in range(int(top) + 1)]:
            p.line([X0 - 1, X0 - .3], [YB - lg(v)] * 2)
            p.text(X0 - 1.5, YB - lg(v), f"{v:,}", z=5.5, ha="right")
        p.text(X0 - 8.5, YB - HB / 2, a.words_word.replace(" ", "\n", 1), ha="right", linespacing=1.05)
        if a.min_words:
            p.line([X0 - .3, XE], [YB - lg(a.min_words)] * 2, INK, .5, zorder=5, ls=(0, (3, 2)))
            p.text(XE + 1, YB - lg(a.min_words), f"{a.min_words:,} needed", GREY, 5.5)
    y = YB + 1.4
    for t in a.tracks:
        col, _s, lab = t.partition("=")
        p.fit(X0 - 1, y + .7, lab or col.replace("_", " "), 34, z=5.5, ha="right")
        for i, v in enumerate(yes(C[col], f"--track {col}")):
            if v is None:
                p.line([xc(i) + CW * .3, xc(i) + CW * .7], [y + .7] * 2, "#aab3b9", .5)
            else:
                p.rect(xc(i) + CW * .11, y, CW * .78, 1.35, YES if v else "white", ec=YES, lw=.35)
            p.add("A", C.copy_id[i], lab or col, "not given" if v is None else "yes" if v else "no", "copies")
        y += 1.85
    if a.tracks:
        p.rect(XE + 1.2, y - 1.85, 2.4, 1.35, YES)
        p.text(XE + 4.3, y - 1.15, "yes; open, no", GREY, 5.5)
    # B ------------------------------------------------------------------------------------------------ the matrix
    fam, grp = (I.family != "").any(), (I.group != "").any()
    y += 5.0
    by = " and ".join(x for x, k in ((a.group_word, grp), (a.family_word, fam)) if k)
    both, nm = int((flow > 0).sum()), int(wmeas.sum())
    p.add("B", "all", f"{a.individuals_word} with at least one low copy; {a.individuals_word} measured", f"{both}; {nm}", "cells")
    p.head(1, y, "B", f"Each copy in each {who}", f"one row per {who}" + (f", grouped by {by}" if by else "") + "; one column per copy, in genomic order",
           f"{both} of {nm} {a.individuals_word}{'' if nm == len(I) else ' with a measured copy'} carry at least one low copy. Low = missing or diverged; the page cannot tell which.", 181)
    YM = y + 13.4
    RH = min(2.4, max(.8, 118 / len(I)))
    gap = min(.55, (143 - RH * len(I)) / max(1, I.groupby(["g", "f"]).ngroups))                 # many small families: narrower gaps, the page stays on one sheet
    names = RH >= 1.85
    yy, pos, box, gbox, prev = YM, [], [], {}, None
    for (g, f), m in I.groupby(["g", "f"], sort=True):
        yy += 0 if prev is None else gap + .6 if g != prev else gap
        y0 = yy
        for _ in m.index:
            pos.append(yy)
            yy += RH
        G = I.group[m.index[0]]
        gbox.setdefault(G, [y0, yy])[1] = yy
        box.append((I.family[m.index[0]], y0, yy, int(wmeas[m.index].sum()), int((flow[m.index] > 0).sum())))
        prev = g
    YE, ypos = yy, dict(zip(I.individual, pos))
    col = {c: i for i, c in enumerate(C.copy_id)}
    miss = False
    for r in D.itertuples():
        x, q = xc(col[r.copy_id]), ypos[r.individual]
        if r.colour:
            p.rect(x, q, CW, RH, r.colour, zorder=2)
            if r.kind and RH > 1.5:
                dot(p, x + CW / 2, q + RH / 2, r.kind, a.kinds)
        elif r.state == "not measured":
            miss = True
            p.line([x + CW * .3, x + CW * .7], [q + RH / 2] * 2, "#aab3b9", .5)
    fx = X0 - (14.5 if names else 2)
    for f, y0, y1, k, nl in box:
        for i in np.flatnonzero(~read):
            hatch(p, xc(i), y0, CW, y1 - y0)
        for i in range(1, n):
            p.line([xc(i)] * 2, [y0, y1], "white", min(.45, CW / 8), zorder=4)
        if names:
            for s in range(1, round((y1 - y0) / RH)):
                p.line([X0, XE], [y0 + s * RH] * 2, "white", .3, zorder=4)
        p.rect(X0, y0, XE - X0, y1 - y0, "none", ec=INK, lw=.4, zorder=7)
        if f and y1 - y0 > 1.7:
            p.fit(fx, (y0 + y1) / 2, f"{f}  {nl} of {k} low" if k else f"{f}  not measured", fx - (9 if grp else 1), z=5.6, ha="right")
            p.line([fx + .8] * 2, [y0 + .15, y1 - .15])
        p.add("B", f or "no family", f"{a.individuals_word} with a low copy", nl if k else "not measured", "cells")
        p.add("B", f or "no family", f"{a.individuals_word} measured", k, "cells")
    if grp:
        for i, (g, (y0, y1)) in enumerate(gbox.items()):
            c = GROUPS[i % len(GROUPS)]
            p.rect(6.6, y0, 1.3, y1 - y0, c)
            if g and y1 - y0 > 2:
                p.fit(5.9, (y0 + y1) / 2, g, 5.4, c, 6, ha="right", fontweight="bold")
    XN, KD = XE + 3.2, 7.3
    XB = XN + KD * 1.75 + 2.5
    unit = min(.9, 12 / max(flow.max(), 1))
    for i, r in enumerate(I.itertuples()):
        q = pos[i]
        if names:
            p.fit(X0 - 2.6, q + RH / 2 + .05, r.label, 11, z=5.5, ha="right")
        if r.mark:
            p.ax.plot(X0 - 1.4, q + RH / 2, marker="o", ms=1.5, mfc=INK, mew=0)
        if np.isfinite(med[i]):
            p.rect(XN, q + RH * .17, min(med[i], 1.75) * KD, RH * .66, BAR)
        if flow[i]:
            p.rect(XB, q + RH * .17, flow[i] * unit, RH * .66, LOW)
            if names:
                p.text(XB + flow[i] * unit + .5, q + RH / 2 + .05, str(flow[i]), z=5.5)
        elif not wmeas[i]:
            p.line([XB + .6, XB + 1.6], [q + RH / 2] * 2, "#aab3b9", .5)
        p.add("B", r.individual, "median dosage of its readable copies", "not measured" if not np.isfinite(med[i]) else round(float(med[i]), 4), "cells")
        p.add("B", r.individual, "low copies", int(flow[i]) if wmeas[i] else "not measured", "cells")
    p.line([XN] * 2, [YM, YE])
    p.line([XB] * 2, [YM, YE])
    p.line([XN + KD] * 2, [YM, YE], INK, .4, ls=(0, (2, 2)))
    p.text(XN, YM - 2.6, "median\ndosage", z=5.6, linespacing=1)
    p.text(XB, YM - 2.6, "low\ncopies", z=5.6, linespacing=1)
    p.text(XN, YE + 1.6, "0", GREY, 5.5, ha="center")
    p.text(XN + KD, YE + 1.6, "1", GREY, 5.5, ha="center")
    small, say = max(5.5, min(5.8, CW * 1.5)), [r.readable and seen[i] > 0 for i, r in enumerate(C.itertuples())]
    if True:
        for i, r in list(enumerate(C.itertuples()))[::every]:
            k = dict(ha="center", fontweight="bold" if nlow[i] else "normal")
            p.fit(xc(i) + CW / 2, YM - 1.5, r.label, CW * every, DARK if nlow[i] else INK, small, **k)
            p.fit(xc(i) + CW / 2, YE + 1.6, str(nlow[i]) if say[i] else "\u2013", CW * every, DARK if nlow[i] else GREY, small, **k)
        p.text(X0 - 1, YM - 1.5, "copy", GREY, 5.8, ha="right")
        p.text(X0 - 1, YE + 1.6, f"{a.individuals_word} with a low call", GREY, 5.8, ha="right")
    for i, r in enumerate(C.itertuples()):
        p.add("B", r.copy_id, f"{a.individuals_word} with a low call", int(nlow[i]) if say[i] else "not measured" if r.readable else "unreadable", "cells")
        p.add("B", r.copy_id, f"{a.individuals_word} measured", int(seen[i]), "cells")
    x, yk = [6.0], [YE + 5.4]

    def key(w, text, fn=None, gap=2.2, z=5.7):
        t = p.text(x[0] + (w + .8 if w else 0), yk[0], text, z=z)
        need = p.width(t)
        if x[0] + w + need > 180:
            x[0], yk[0] = 6.0, yk[0] + 3
            t.set_position((x[0] + (w + .8 if w else 0), yk[0]))
        if fn:
            fn(x[0], yk[0] - .9)
        x[0] += (w + .8 if w else 0) + need + gap
    sw = lambda c: (lambda u, v: p.rect(u, v, 2.8, 1.8, c))
    key(0, "found, dosage")
    for v, t in zip(BLUE_AT, ("\u2264 0.25", "0.5", "1", "1.5", "\u2265 2")):
        key(2.8, t, sw(blue(v)), 1.6)
    used = [k for k in a.kinds if k in set(low.kind)]
    if len(low) and not used:
        key(2.8, "low", sw(LOW))
    if used:
        key(0, "low:", gap=1.2)
        for k in used:
            key(2.8, k, lambda u, v, k=k: (p.rect(u, v, 2.8, 1.8, LOW), dot(p, u + 1.4, v + .9, k, a.kinds)), 1.6)
        if (low.kind == "").any():
            key(2.8, "not read further", sw(LOW))
    if (D.state == "unclear").any():
        key(2.8, "few words found, dosage not low", sw(UNCLEAR))
    if (~read).any():
        key(2.8, "unreadable copy", lambda u, v: hatch(p, u, v, 2.8, 1.8))
    if every > 1:
        key(0, f"every {every}{'nd' if every == 2 else 'rd' if every == 3 else 'th'} copy is labelled")
    if miss:
        key(2, "not measured", lambda u, v: p.line([u, u + 1.8], [v + .9] * 2, "#aab3b9", .6))
    if I.mark.any():
        key(1.2, a.mark_word, lambda u, v: p.ax.plot(u + .6, v + .9, marker="o", ms=1.6, mfc=INK, mew=0))
    # C ------------------------------------------------------------------------------------------------ share found
    y = yk[0] + 6.8
    d = D[D.state.isin(["found", "low", "unclear"]) & D.share_found.notna()]                 # a given state may come without a share
    under = int((d.share_found < a.min_found).sum())
    p.head(1, y, "C", f"Share of the {a.words_word} found", f"one dot per {who}, coloured as in B; black line, median" + ("; control, words of single-copy genes" if I.control_share.notna().any() else ""),
           f"In {under:,} of {len(d):,} measured cells fewer than {100 * a.min_found:g}% of the words were found.", 181)
    p.add("C", "all cells", "cells under the limit; cells with a share", f"{under}; {len(d)}", "cells")
    PT, PH = y + 10.5, 24.0
    fy = lambda v: PT + PH * (1 - v)
    rng, half = np.random.default_rng(1), CW * .33
    for v in (a.min_found, .5, .8):
        p.line([X0, XE], [fy(v)] * 2, INK if v == a.min_found else LINE, .45, zorder=1, ls=(0, (3, 2)))
    p.line([X0 - .3] * 2, [fy(0), fy(1)])
    p.line([X0 - .3, XE], [fy(0)] * 2)
    tick = sorted({0, a.min_found, .5, .8, 1})
    for v in [v for v in tick if v == a.min_found or abs(v - a.min_found) > .07]:
        p.line([X0 - 1, X0 - .3], [fy(v)] * 2)
        p.text(X0 - 1.5, fy(v), f"{100 * v:g}%", z=5.5, ha="right")
    for i, r in enumerate(C.itertuples()):
        g = d[d.copy_id == r.copy_id]
        m = xc(i) + CW / 2
        if not r.readable:
            hatch(p, xc(i) + CW * .11, PT, CW * .78, PH)
        elif len(g):
            p.ax.scatter(m + rng.uniform(-half, half, len(g)), fy(g.share_found.to_numpy()), s=2.6, c=list(g.colour), lw=.15, edgecolors="white", zorder=4)
            p.line([m - half * 1.2, m + half * 1.2], [fy(g.share_found.median())] * 2, INK, .9, zorder=5)
            p.add("C", r.copy_id, "median share found", round(float(g.share_found.median()), 4), "cells")
        if i % every == 0:
            p.fit(m, fy(0) + 1.9, r.label, CW * every, DARK if nlow[i] else INK, small, ha="center", fontweight="bold" if nlow[i] else "normal")
    p.text(X0 - 1, fy(0) + 1.9, "copy", GREY, 5.8, ha="right")
    v = I.control_share.dropna()
    if len(v):
        m = XE + 5
        p.ax.scatter(m + rng.uniform(-1.3, 1.3, len(v)), fy(v.to_numpy()), s=2.6, c=GREY, lw=.15, edgecolors="white", zorder=4)
        p.line([m - 1.6, m + 1.6], [fy(v.median())] * 2, INK, .9, zorder=5)
        p.line([m - 2, m + 2], [fy(0)] * 2)
        p.text(m, fy(0) + 1.9, "control", z=5.5, ha="center")
        p.add("C", "control", "median share found", round(float(v.median()), 4), "individuals")
        p.add("C", "control", "smallest and largest share", f"{v.min():.4f}; {v.max():.4f}", "individuals")
    edges = [0, a.min_found] + [x for x in (.5, .8) if x > a.min_found] + [1.0000001]
    xt = XE + 10.5
    p.text(xt, PT - 2, f"cells of {len(d):,}", GREY, 5.6)
    for u, w in zip(edges[:-1], edges[1:]):
        k = int(((d.share_found >= u) & (d.share_found < w)).sum())
        t = f"< {100 * w:g}%" if u == 0 else f"\u2265 {100 * u:g}%" if w > 1 else f"{100 * u:g}\u2013{100 * w:g}%"
        p.text(xt + 5, fy((u + min(w, 1)) / 2), f"{k:,}", z=5.8, ha="right", fontweight="bold")
        p.text(xt + 6, fy((u + min(w, 1)) / 2), t, GREY, 5.5)
        p.add("C", "all cells", "share found " + t, k, "cells")
    p.size(fy(0) + 5)
    p.told = ([] if names else [f"rows of {RH:.1f} mm have no room for the names of the {a.individuals_word}"]) + ([f"{sum(1 for b in box if b[0] and b[2] - b[1] <= 1.7)} {a.family_word} names not printed, no room"] if any(b[0] and b[2] - b[1] <= 1.7 for b in box) else [])
    if p.h > 247:
        p.told.append(f"the page is {p.h:.0f} mm high, more than a sheet of 247 mm")
    D["x_mm"], D["y_mm"] = [xc(col[c]) + CW / 2 for c in D.copy_id], [ypos[s] + RH / 2 for s in D.individual]
    return p


def _add(sub, report_args):
    p = sub.add_parser("copy-matrix-page", help="figure page: every copy of one gene cluster in every individual (dosage, low calls), with the map of the copies and the share of marker words found")
    p.add_argument("--cells", required=True, help="copy_id, individual, share_found (0 to 1), dosage [, state, kind]. `kind` says what the reads of a low copy look like. Rows of other copies are ignored")
    p.add_argument("--copies", required=True, help="copy_id, contig, start0, end (0-based half-open) [, label, readable (yes / no), words, columns for --track]; one cluster")
    p.add_argument("--individuals", required=True, help="individual [, label, family, group, mark (yes / no), control_share]; drawn in this order, families kept together")
    p.add_argument("--min-found", dest="min_found", type=float, default=.2, help="share of the words from which a copy counts as found")
    p.add_argument("--low-dosage", dest="low_dosage", type=float, default=.35, help="under this dosage a copy that is not found is low")
    p.add_argument("--min-words", dest="min_words", type=int, default=0, help="line in panel A: words a copy needs to be readable")
    p.add_argument("--track", dest="tracks", action="append", default=[], metavar="COLUMN=TEXT", help="yes / no row under the copies, e.g. intact='gene model intact'")
    p.add_argument("--kinds", default="", help="up to three values of `kind`, comma-separated: drawn as dark dot, white dot, dash")
    p.add_argument("--title", default="", help="title of panel A")
    p.add_argument("--individual-word", dest="individual_word", default="individual")
    p.add_argument("--individuals-word", dest="individuals_word", default="individuals")
    p.add_argument("--family-word", dest="family_word", default="family")
    p.add_argument("--group-word", dest="group_word", default="group")
    p.add_argument("--mark-word", dest="mark_word", default="marked")
    p.add_argument("--words-word", dest="words_word", default="marker words", help="name of the words, e.g. 'copy-specific 31-mers'")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--out", required=True, help="output base path (no extension)")


def cmd(a):
    a.kinds = [x.strip() for x in a.kinds.split(",") if x.strip()]
    if len(a.kinds) > 3:
        sys.exit("--kinds: at most three")
    if len(a.tracks) > 8:
        sys.exit("--track: at most eight rows")
    D, C, I, left = load(a)
    new = sorted(set(D.kind) - {""} - set(a.kinds))
    if a.kinds and new:
        sys.exit(f"--kinds: the cells also hold {new[0]}")
    p = draw(D, C, I, a)
    bad = p.problems()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    for x in ("png", "pdf"):
        p.fig.savefig(f"{a.out}.{x}", dpi=a.dpi)
    p.plt.close(p.fig)
    pd.DataFrame(p.v, columns=["panel", "item", "quantity", "value", "source"]).to_csv(a.out + "_VALUES.tsv", sep="\t", index=False, lineterminator="\n")
    c = D[["copy_id", "individual", "share_found", "dosage", "state", "kind", "colour", "x_mm", "y_mm"]].round(4)
    c.to_csv(a.out + "_CELLS.tsv", sep="\t", index=False, lineterminator="\n")
    s = D.state.value_counts()
    never = [c for c in C.copy_id[C.readable.astype(bool)] if not D.state[D.copy_id == c].isin(["found", "low", "unclear"]).any()]
    told = ([("rows of other copies, not used", "", left)] if left else []) + [("readable copy without a measured cell, in no denominator", c, 1) for c in never] + [("note", t, 1) for t in p.told] + [("text problem: " + str(b[0]), " | ".join(map(str, b[1:])), 1) for b in bad]
    pd.DataFrame(told, columns=["check", "item", "value"]).to_csv(a.out + "_AUDIT.tsv", sep="\t", index=False, lineterminator="\n")
    print(f"written {a.out}.png, .pdf, _VALUES.tsv, _CELLS.tsv, _AUDIT.tsv; {len(C)} copies, {len(I)} individuals; " + ", ".join(f"{k} {s[k]:,}" for k in STATES if k in s)
          + (f"; {left:,} rows of other copies not used" if left else "") + f"; text problems {len(bad)}")
    for t in p.told:
        print("  note |", t)
    for b in bad[:10]:
        print("  text", *b, sep=" | ")


ports.register("copy-matrix-page", _add, cmd)
