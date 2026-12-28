"""Page of the marker-word catalogue (port of Extended Data Fig. 9 of MS2B, 28 Dec 2026). Drawing only: every number comes from the tables of
`measure word-catalogue`; every number drawn is written to <out>_VALUES.tsv.

A words by place and level; B every copy, its words by level; C place along the gene; D map of one chosen group; E share of copies told apart per group."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

INK, GREY, LINE, SEVERAL, NONE = "#17252D", "#5d6972", "#d9dfe2", "#5a6670", "#cfd6da"
LEVELS = ["#5b2a86", "#e08a00", "#f3c64b", "#b07aa1", "#5f9e8f", "#8c6d5a", "#4a7fd6"]
GENOMES = ["#2f7fc1", "#d9482f", "#7a6a2f", "#148f77", "#8c510a", "#6b479c"]
SETS = [INK, LEVELS[0]]
PLACES = [("CDS", "coding exon"), ("UTR", "untranslated exon"), ("junction", "exon\u2013exon junction (RNA)"), ("donor", "splice donor site"), ("acceptor", "splice acceptor site"),
          ("intron", "intron"), ("upstream", "upstream")]
APART = {"coding words": 1, "UTR, splice-site or junction words": 2, "intron words": 2, "intron words (sample)": 2}
MOST_GROUPS = 46
NOT_ASSESSED = ["not counted in full", "no readable sequence", "no gene model"]


def table(folder, name, text=()):
    p = os.path.join(folder, name)
    if not os.path.isfile(p):
        sys.exit(f"--catalogue: {name} is not in {folder}")
    with open(p, encoding="utf-8") as fh:
        n = 0
        for x in fh:
            if not x.startswith("#"):
                break
            n += 1
    return pd.read_csv(p, sep="\t", skiprows=n, keep_default_na=False, na_values=[""], dtype={x: str for x in ("copy_id", "set", "genome", "gene", "contig", "transcript", *text)}, low_memory=False)


def short(v):
    return f"{v / 1e6:.2f} M" if v >= 999500 else f"{v / 1e3:.0f} k" if v >= 99950 else f"{v / 1e3:.1f} k" if v >= 1000 else str(int(v))


def bp(v):
    return f"{v / 1000:g} kb" if v >= 1000 else f"{v} bp"


def iv(s):
    return [tuple(map(int, x.split("-"))) for x in s.split(";")] if isinstance(s, str) and s else []


def groups_told_apart(D, col, wanted=None):
    """per value of `col`: copies, share told apart by coding words, share told apart by any word of the gene body"""
    c = D[D[col].notna() & ~D.told_apart_by.isin(NOT_ASSESSED)]
    k = c.told_apart_by.map(APART).fillna(0)
    g = pd.DataFrame(dict(group=c[col].astype(str), coding=k == 1, any_=k > 0)).groupby("group").agg(copies=("coding", "size"), coding=("coding", "mean"), any_=("any_", "mean"))
    if wanted is not None:
        return g[g.index.isin(wanted)]
    return g[g.copies > 1].sort_values("copies", ascending=False, kind="stable").head(MOST_GROUPS)


class Page:
    def __init__(self, w=183.0):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 6, "pdf.fonttype": 42, "text.color": INK})
        self.plt, self.w = plt, w
        self.fig = plt.figure(figsize=(w / 25.4, 10), dpi=300)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w)
        self.ax.axis("off")
        self.t, self.v, self.cut = [], [], []
        self.size(250)

    def size(self, h):
        self.h = h
        self.fig.set_size_inches(self.w / 25.4, h / 25.4)
        self.ax.set_ylim(h, 0)

    def text(self, x, y, s, c=INK, z=6, **k):
        t = self.ax.text(x, y, s, color=c, fontsize=z, **{**dict(ha="left", va="center", parse_math=False), **k})      # a $ in a name is a $
        self.t.append(t)
        return t

    def width(self, t):
        return t.get_window_extent(self.fig.canvas.get_renderer()).width / self.fig.dpi * 25.4

    def fit(self, x, y, s, room, *a, **k):
        t, whole = self.text(x, y, s, *a, **k), s
        while self.width(t) > room and len(s) > 4:
            s = s[:-1]
            t.set_text(s.rstrip() + "\u2026")
        if s != whole:
            self.cut.append(whole)
        return t

    def line(self, x, y, c=INK, w=.5, **k):
        self.ax.plot(x, y, color=c, lw=w, **{**dict(solid_capstyle="butt"), **k})

    def rect(self, x, y, w, h, c, **k):
        from matplotlib.patches import Rectangle
        self.ax.add_patch(Rectangle((x, y), w, h, fc=c, **{**dict(ec="none", lw=0), **k}))

    def head(self, x, y, letter, title, sub, reading, room):
        self.text(x, y, letter, z=9, fontweight="bold")
        self.fit(x + 4.2, y, title, room - 4.2, z=7.2, fontweight="bold")
        self.fit(x + 4.2, y + 3.3, sub, room - 4.2, GREY, 5.6)
        if reading:
            self.fit(x + 4.2, y + 6.2, reading, room - 4.2, INK, 5.8)

    def add(self, panel, item, what, value, source):
        self.v.append((panel, item, what, value, source))

    def axis(self, x0, x1, y, h):
        for v in (0, .25, .5, .75, 1):
            self.line([x0, x1], [y - h * v] * 2, LINE, .35, zorder=0)
            self.text(x0 - 1, y - h * v, f"{v * 100:.0f}%", z=5.5, ha="right")

    def problems(self):
        """text over text, outside the page, or shortened to fit"""
        self.fig.canvas.draw()
        r, f = self.fig.canvas.get_renderer(), self.fig.bbox
        q = [(t.get_text(), t.get_window_extent(r)) for t in self.t if t.get_text().strip()]
        out = [("outside", a, "") for a, b in q if b.x0 < f.x0 - 1 or b.x1 > f.x1 + 1 or b.y0 < f.y0 - 1 or b.y1 > f.y1 + 1]
        return [("shortened", x, "") for x in self.cut] + out + [("overlap", a, c) for i, (a, b) in enumerate(q) for c, d in q[i + 1:] if min(b.x1, d.x1) - max(b.x0, d.x0) > 2 and min(b.y1, d.y1) - max(b.y0, d.y0) > 3]


def draw(folder, sets=(), group_by="", listed=None, labels=None, map_title=""):
    from matplotlib.colors import LinearSegmentedColormap
    with open(os.path.join(folder, "CATALOGUE.json"), encoding="utf-8") as fh:
        J = json.load(fh)
    S, D, PR = table(folder, "WORDS_BY_PLACE.tsv"), table(folder, "COPIES.tsv", J["group_columns"]), table(folder, "PROFILE.tsv")
    M = table(folder, "MAP.tsv") if "MAP.tsv" in J["files"] else None           # never a map of another run
    names, genomes, smp, k = J["levels"], J["genomes"], J["sample"], J["k"]
    sets = list(sets) or J["sets"][:2]
    if [s for s in sets if s not in J["sets"]] or len(sets) > 2 or len(set(sets)) != len(sets):
        sys.exit(f"--sets: one or two of {', '.join(J['sets'])}")
    if len(genomes) > len(GENOMES):
        sys.exit(f"at most {len(GENOMES)} genomes can be drawn")
    if len(names) - 1 > len(LEVELS):
        sys.exit("more levels than colours")
    lab = lambda x: (labels or {}).get(x, x.replace("_", " "))
    ld = {l: l if l in (names[0], names[-1]) else "one " + next((labels[x] for x in (l[4:], l[4:].replace(" ", "_")) if x in (labels or {})), l[4:]) for l in names}
    LC = dict(zip(names, LEVELS[:len(names) - 1] + [NONE]))
    p, main = Page(), sets[0]
    # A ------------------------------------------------------------------------------------------------ words by place and level
    q = S[S.set == main]
    q = q.assign(rank=(q.count_type != "EXACT").astype(int)).sort_values("rank", kind="stable").drop_duplicates(["place", "level"]).set_index(["place", "level"])
    pl = [(a, b if a != "upstream" else f"{bp(J['upstream'])} upstream") for a, b in PLACES if (a, names[0]) in q.index and sum(q.loc[(a, l)].different_words for l in names)]
    if not pl:
        sys.exit(f"--sets: no counted word in the set {main}: nothing to draw")
    n0 = int((D.set == main).sum())
    x0, y0, rh = 32.0, 20.0, 6.3
    cw = 82.0 / len(names)
    est = any(q.loc[(a, names[0])].count_type != "EXACT" for a, _ in pl)
    a = pl[0][0]
    tot = sum(q.loc[(a, l)].different_words for l in names)
    p.head(1, 3.6, "A", "How many marker words, where, and how specific", f"different {k}-letter words in {n0:,} {lab(main)}; colour, share of the row" + (f"; \u2248, estimated from 1 word in {smp}" if est else ""),
           f"Of the {pl[0][1]} words, {100 * q.loc[(a, names[0])].different_words / tot:.0f}% occur in one copy only.", 117)
    for j, l in enumerate(names):
        p.fit(x0 + cw * (j + .5), 16.4, ld[l], cw - 1, ha="center", fontweight="bold")
        p.rect(x0 + cw * j + .4, 17.9, cw - .8, .9, LC[l])
    for i, (a, b) in enumerate(pl):
        y = y0 + i * rh
        p.text(x0 - 1.5, y + rh / 2 - .2, b, z=6.2, ha="right")
        tot = sum(q.loc[(a, l)].different_words for l in names)
        for j, l in enumerate(names):
            r = q.loc[(a, l)]
            v = int(r.different_words)
            col = LinearSegmentedColormap.from_list("", ["#ffffff", LC[l] if l != names[-1] else "#93a0a8"])(.10 + .85 * (v / tot) ** .7)
            p.rect(x0 + cw * j + .4, y + .3, cw - .8, rh - .6, col)
            approx = r.count_type != "EXACT"
            p.text(x0 + cw * (j + .5), y + 2.2, ("\u2248 " if approx else "") + short(v), "white" if np.dot(col[:3], [.3, .59, .11]) < .55 else INK, 6.2, ha="center", fontweight="bold")
            parts = [(f"only in {g}", int(r[f"only_in_{g}"]), GENOMES[i_]) for i_, g in enumerate(genomes)] + [("in several genomes", int(r.in_several_genomes), SEVERAL)]
            x, w = x0 + cw * j + 2, cw - 4
            if len(genomes) > 1:
                p.rect(x - .12, y + 3.88, w + .24, 1.24, "white")
                for _n, z, c in parts:
                    p.rect(x, y + 4, w * z / max(v, 1), 1, c)
                    x += w * z / max(v, 1)
            p.add("A", a, l + (" (estimated)" if approx else ""), v, "WORDS_BY_PLACE")
            for n_, z, _c in parts:
                p.add("A", a, f"{l}, {n_}", z, "WORDS_BY_PLACE")
    yA = y0 + len(pl) * rh + 2.2
    if len(genomes) > 1:
        x = x0 + .4
        for t, c in [(f"in {lab(g)} only", GENOMES[i]) for i, g in enumerate(genomes)] + [("in both" if len(genomes) == 2 else "in several", SEVERAL)]:
            p.rect(x, yA - .6, 2.6, 1.2, c)
            x += 6 + p.width(p.text(x + 3.3, yA, t, z=5.6))
    # B ------------------------------------------------------------------------------------------------ every copy
    xb, pre, all_ = 120.5, "" if smp == 1 else "sampled_", "words_all"
    p.head(xb, 3.6, "B", "Words of each copy, by level", "one thin column = one copy" + (f"; 1 word in {smp} counted" if smp > 1 else ""), "", 60)
    lv, yb = [f"{pre}level_{n.replace(' ', '_')}" for n in names], 12.6
    for s in sets:
        d = D[(D.set == s) & (D[pre + all_].fillna(0) > 0)]
        if not len(d):
            continue
        a = d[lv].to_numpy(float) / d[pre + all_].to_numpy(float)[:, None]
        a = a[np.lexsort((-a[:, 1:-1].sum(1), -a[:, 0]))]
        hh, y1, xx, b = 18.6, yb + 20.6, np.linspace(xb + 4.2, xb + 60.2, len(a) + 1), np.zeros(len(a))
        for j, l in enumerate(names):
            t = b + a[:, j]
            p.ax.fill_between(xx, np.r_[y1 - hh * b, y1 - hh * b[-1]], np.r_[y1 - hh * t, y1 - hh * t[-1]], step="post", color=LC[l], lw=0)
            b = t
        for v in (0, .5, 1):
            p.line([xb + 3.4, xb + 4.2], [y1 - hh * v] * 2)
            p.text(xb + 3, y1 - hh * v, f"{v * 100:.0f}%", z=5.5, ha="right")
        md = float(np.median(a[:, 0]))
        m = p.text(xb + 60.2, yb, f"median in one copy only: {md * 100:.0f}%", LC[names[0]], 5.8, ha="right", fontweight="bold")
        p.fit(xb + 4.2, yb, f"{len(a):,} {lab(s)}", 55 - p.width(m), z=6.2, fontweight="bold")
        p.add("B", s, "copies", len(a), "COPIES")
        p.add("B", s, "median share of copy-specific words", round(md, 4), "COPIES")
        p.add("B", s, "copies without a copy-specific word" + (" in the sample" if smp > 1 else ""), int((a[:, 0] == 0).sum()), "COPIES")
        yb += 25.6
    # C ------------------------------------------------------------------------------------------------ along the gene
    yc = max(yA, yb - 3) + 8
    x_, h_, y_ = 11.0, 30.0, yc + 43
    seg = [("upstream", f"{bp(J['upstream'])}\nupstream", 11), ("first exon", "first\nexon", 8), ("first intron", "first\nintron", 10), ("inner exons", "inner\nexons", 8), ("inner introns", "inner\nintrons", 10), ("last intron", "last\nintron", 10),
           ("last exon", "last\nexon", 8)]
    G = PR.drop_duplicates("set").set_index("set").genes_with_4_or_more_exons if len(PR) else {}
    have = [s for s in sets if s in G]
    ends, bottom = "", y_
    if have:
        m = PR[(PR.set == main) & PR.segment.isin(["inner exons", "inner introns"])].groupby("segment").mean_share_copy_specific.mean()
        if len(m) == 2:
            ends = f"{lab(main)[:1].upper() + lab(main)[1:]}: {100 * m['inner exons']:.0f}% in inner exons, {100 * m['inner introns']:.0f}% in inner introns."
    p.head(1, yc, "C", "Where along the gene the copy-specific words lie", "share of words found in one copy only; mean of the genes with at least 4 exons" + (f"; 1 word in {smp}, junctions all" if smp > 1 else ""), ends if have else "No gene with at least 4 exons.", 98)
    if have:
        p.axis(x_, x_ + 85, y_, h_)
        x = x_
        for sname, text, w in seg:
            if "exon" in sname:
                p.rect(x + .2, y_ + 1.2, w - .4, 2, "#4a5a64")
            else:
                p.line([x + .2, x + w - .2], [y_ + 2.2] * 2, "#4a5a64", .8, ls="-" if sname != "upstream" else (0, (2, 1.4)))
            p.text(x + w / 2, y_ + 6.3, text, z=5.5, ha="center", linespacing=.95)
            for s in have:
                d = PR[(PR.set == s) & (PR.segment == sname)].sort_values("bin")
                p.line(x + .5 + (d.bin + .5) / 10 * (w - 1), y_ - h_ * d.mean_share_copy_specific, SETS[::-1][sets.index(s)], 1.1, zorder=4)
                for b, v in zip(d.bin, d.mean_share_copy_specific):
                    p.add("C", sname, f"{s}, part {b + 1} of 10", round(float(v), 5), "PROFILE")
            x += w
        x += 3.5
        for sname, text in (("donor", "donor\nsite"), ("acceptor", "acceptor\nsite"), ("junction", "RNA\njunction")):
            for s in have:
                v = PR[(PR.set == s) & (PR.segment == sname)].mean_share_copy_specific
                if len(v):
                    p.ax.scatter([x + (1.9 if sets.index(s) == 0 else .1)], [y_ - h_ * v.iloc[0]], s=16, color=SETS[::-1][sets.index(s)], lw=0, zorder=4)
                    p.add("C", sname, s, round(float(v.iloc[0]), 5), "PROFILE")
            p.text(x + 1, y_ + 6.3, text, z=5.5, ha="center", linespacing=.95)
            x += 7.4
        x = x_
        for s in have:
            c = SETS[::-1][sets.index(s)]
            p.line([x, x + 4], [yc + 9.6] * 2, c, 1.3)
            x += 9 + p.width(p.text(x + 5, yc + 9.6, f"{lab(s)} ({int(G[s]):,})", c, 5.8))
        bottom = y_ + 9
    # D ------------------------------------------------------------------------------------------------ map
    if M is not None and len(M):
        bottom = max(bottom, word_map(p, M, names, LC, 102.0, yc, map_title, ld, k))
    # E ------------------------------------------------------------------------------------------------ groups told apart
    col = group_by or (J["group_columns"][-1] if J["group_columns"] else "")
    if col:
        if col not in D:
            sys.exit(f"--group-by: COPIES.tsv has no column {col}")
        d = D[D.set == main]
        g = groups_told_apart(d, col, None if listed is None else set(listed.value))
        if len(g) > 60:
            sys.exit("--groups: at most 60 groups can be drawn on one page")
        if len(g):
            bottom = told_apart(p, d, g, lab(main), lab(col), col, listed, J, bottom + 7, listed is None)
    p.size(bottom + 2)
    return p


def word_map(p, M, names, LC, x, y, title, ld, kk):
    """copies with the most frequent number of exons, exons to one scale, introns squeezed to one width; read from the 5' end"""
    e = M.drop_duplicates("copy_id")
    n = e.exons.map(lambda s: len(iv(s)))
    ne = int(n[n > 0].mode().iloc[0]) if (n > 0).any() else 0
    allc, e = len(e), e[n == ne].sort_values(["genome", "contig", "start0"])
    if not ne:
        return y
    spec = []
    size = np.array([[b - a for a, b in (iv(s) if st != "-" else iv(s)[::-1])] for s, st in zip(e.exons, e.strand)], float)
    intr = [b0 - a1 for s in e.exons for (_a, a1), (b0, _b) in zip(iv(s), iv(s)[1:])]
    room, iw = 80.0, min(5.2, 30.0 / max(ne - 1, 1))
    mx = np.percentile(size, 90, axis=0)
    sc = (room - 3 - (ne - 1) * iw) / mx.sum()
    x0 = x + 1 + np.r_[0, np.cumsum(mx * sc + iw)][:ne]
    by, yt = dict(tuple(M.groupby("copy_id", sort=False))), y + 12.4
    rh = min(1.7, 40 / len(e))
    code = {l: i for i, l in enumerate(names)}
    from matplotlib.patches import Rectangle
    from matplotlib.collections import PatchCollection
    R = {c: [] for c in LC.values()}
    for i, r in enumerate(e.itertuples()):
        E = iv(r.exons)
        E = E if r.strand != "-" else E[::-1]
        d, yy = by[r.copy_id], yt + i * rh
        pos = np.full(r.end - r.start0, len(names), np.int8)                     # len(names) = no readable word: left white
        for a, b, l in zip(d.from0, d.to0, d.level):
            pos[max(a - r.start0, 0):max(b - r.start0, 0)] = code.get(l, len(names))
        t_ = int(d.to0.max()) - r.start0
        if 0 < t_ < len(pos) and len(pos) - t_ < kk:                           # a word is drawn at its first base: the last bases follow the last word
            pos[t_:] = pos[t_ - 1]
        got = d[d.level != "no word"]
        w_ = (np.minimum(got.to0, r.end - kk + 1) - np.maximum(got.from0, r.start0)).clip(lower=0)      # words inside the gene only
        spec.append(float(w_[got.level == names[0]].sum() / max(w_.sum(), 1)))
        p.add("D", r.copy_id, "share of its gene words found in one copy only", round(spec[-1], 4), "MAP")

        def strip(a, b, xa, w, h, yq, lim=1e9):
            v = pos[a - r.start0:b - r.start0]
            v = v if r.strand != "-" else v[::-1]
            if not len(v):
                return
            s = np.flatnonzero(np.r_[True, v[1:] != v[:-1]])
            u = w / len(v)
            for a_, b_ in zip(s, np.r_[s[1:], len(v)]):
                if xa + a_ * u < lim and v[a_] < len(names):
                    R[LC[names[v[a_]]]].append(Rectangle((xa + a_ * u, yq), min((b_ - a_) * u, lim - xa - a_ * u), h))
        cs = iv(r.cds)
        for k, (a, b) in enumerate(E):
            lim = x0[k] + mx[k] * sc + .6
            cut = sorted({a, b} | {v for c in cs for v in c if a < v < b})
            pieces = list(zip(cut, cut[1:]))
            xs = x0[k]
            for a_, b_ in pieces if r.strand != "-" else pieces[::-1]:
                co = any(c[0] <= a_ and b_ <= c[1] for c in cs)
                strip(a_, b_, xs, (b_ - a_) * sc, rh * (.82 if co else .46), yy + (0 if co else rh * .18), lim)
                xs += (b_ - a_) * sc
            if xs > lim + .05:                                                 # longer than nine copies in ten: cut, marked
                p.line([lim + .1, lim + .55, lim + .1], [yy + rh * .12, yy + rh * .41, yy + rh * .7], INK, .5, zorder=6)
            if k < ne - 1:
                a2, b2 = (b, E[k + 1][0]) if r.strand != "-" else (E[k + 1][1], a)
                xs = min(xs, lim) + (.75 if xs > lim + .05 else .25)
                strip(a2, b2, xs, max(x0[k + 1] - xs - .25, .1), rh * .3, yy + rh * .26)
    for c, v in R.items():
        if v:
            p.ax.add_collection(PatchCollection(v, fc=c, ec="none", lw=0))
    sub = "one row = one copy; thin, untranslated; >, cut" + (f"; introns not to scale ({bp(min(intr)) if min(intr) < 1000 else bp(round(min(intr), -2))} to {bp(max(intr)) if max(intr) < 1000 else bp(round(max(intr), -2))})" if intr else "")
    left = allc - len(e)
    p.head(x + 1, y, "D", title or "Word map of the chosen group", sub, (f"{len(e)} of {allc} copies, those with {ne} exon{'s' if ne > 1 else ''}" if left else f"{len(e)} copies with {ne} exon{'s' if ne > 1 else ''}") + f"; {100 * min(spec):.0f} to {100 * max(spec):.0f}% of words in one copy only", 79)
    for k in range(ne):
        w = mx[k] * sc
        if w > 2 or ne <= 12:
            p.text(x0[k] + w / 2, yt - 1.4, f"exon {k + 1}" if w > 6 else str(k + 1), GREY, 5.5, ha="center")
    p.add("D", "copies drawn", "copies", len(e), "MAP")
    p.add("D", "copies with another number of exons", "copies", left, "MAP")
    y1, xk = yt + len(e) * rh + 2, x + 1
    for l in names:
        t = p.text(xk + 2.8, y1, ld[l], z=5.6)
        w = p.width(t)
        if xk + 2.8 + w > x + room and xk > x + 1:
            xk, y1 = x + 1, y1 + 3
            t.set_position((xk + 2.8, y1))
        p.rect(xk, y1 - .65, 2.2, 1.3, LC[l])
        xk += 5.4 + w
    return y1 + 2


def told_apart(p, d, g, what, group, col, listed, J, y, largest):
    num = {}
    if listed is not None:
        num = {r.value: (r.label, r.colour or LEVELS[0]) for r in listed.itertuples()}
    g = g.assign(k=[str(x) for x in g.index]).sort_values(["coding", "any_", "k"], kind="stable")
    miss = d[d.told_apart_by.isin(NOT_ASSESSED)]
    out = miss[col].astype(str).value_counts()
    c = d[~d.told_apart_by.isin(NOT_ASSESSED)].told_apart_by.map(APART).fillna(0)
    need = J["min_words"]
    p.head(1, y, "E", f"Share of copies that can be told apart, per {group}", f"told apart = at least {need} words found in this copy only" + (f" (in an intron {J['sampled_intron_words']} of the sampled words)" if J["sample"] > 1 else "") + "; open, coding words alone; filled, any word of the gene" + (f"; the {len(g)} largest" if largest else ""),
           f"Of all {len(c):,} {what}, {100 * (c == 1).mean():.0f}% are told apart by coding words and {100 * (c > 0).mean():.0f}% by any word of the gene." + (f" {len(miss)} more could not be assessed." if len(miss) else ""), 181)
    x0, w, h, y1 = 11.0, 171.0, 26.0, y + 37
    p.axis(x0, x0 + w, y1, h)
    dx = w / len(g)
    for i, r in enumerate(g.itertuples()):
        x = x0 + dx * (i + .5)
        t, cc = num.get(r.Index, (str(i + 1), LEVELS[0]))
        p.line([x, x], [y1 - h * r.coding, y1 - h * r.any_], cc, 1, zorder=2)
        p.ax.scatter([x], [y1 - h * r.any_], s=13, color=cc, ec=INK, lw=.35, zorder=3)
        p.ax.scatter([x], [y1 - h * r.coding], s=13, fc="white", ec=cc, lw=.9, zorder=4)
        p.text(x, y1 + 3.2, t, INK, 5.5, ha="center", fontweight="bold")
        p.text(x, y1 + 6.2, str(int(r.copies)), GREY, 5.5, ha="center")
        for a, v in (("number on the axis", t), ("copies", int(r.copies)), ("copies not assessed, left out", int(out.get(r.Index, 0))), ("share told apart, coding words", round(float(r.coding), 4)), ("share told apart, any word of the gene", round(float(r.any_), 4))):
            p.add("E", r.Index, a, v, "COPIES")
    p.text(x0 - 1, y1 + 3.2, "no.", GREY, 5.5, ha="right")
    p.text(x0 - 1, y1 + 6.2, "copies", GREY, 5.5, ha="right")
    left = [f"{num.get(x, (str(i + 1),))[0]} ({out[x]})" for i, x in enumerate(g.index) if x in out]
    p.fit(x0, y1 + 9.4, f"no. = {group}, listed in the table of values" + (f"; copies without a readable sequence or gene model, left out: no. {', '.join(left)}" if left else ""), 170, GREY, 5.5)
    return y1 + 11
