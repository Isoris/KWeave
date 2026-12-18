"""WL58 W3: building blocks of the self-contained cluster reports: SVG figures as strings (no plotting library), HTML
tables with stable object ids, page / block assembly, the page script (tabs, group filter, comparison, sorting, copy
and download buttons, object links). No external resource is referenced."""
from __future__ import annotations

import html
import math

import numpy as np
import pandas as pd

NAVY, GREY, LIGHT = "#17252D", "#8a949b", "#e9edf0"
COL = {"all fish": "#17252D", "lower": "#2a9d8f", "upper": "#e8a33a", "group": "#6b4fa0", "family": "#2f7fc1", "residual": "#c9d1d6", "projection": "#8a949b"}
FONT = "Arial, Helvetica, sans-serif"


def esc(s):
    return html.escape(str(s), quote=True)


def oid(x):
    """HTML id of a stable object id."""
    return "obj-" + "".join(ch if ch.isalnum() else "_" for ch in str(x))


def num(v, nd=3):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        if float(v).is_integer() and abs(v) < 1e9:
            return str(int(v))
        return f"{v:.{nd}f}" if abs(v) >= 10 ** (-nd) else f"{v:.2g}"
    return str(v)


# ---------------------------------------------------------------------------------------------- SVG
class Svg:
    def __init__(self, w, h, title):
        self.w, self.h, self.title, self.el = w, h, title, []

    def add(self, s):
        self.el.append(s)

    def text(self, x, y, s, size=11, anchor="start", weight="normal", fill=NAVY, rot=None, tip=None):
        tr = f' transform="rotate({rot} {x:.1f} {y:.1f})"' if rot is not None else ""
        t = f"<title>{esc(tip)}</title>" if tip else ""
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{fill}"{tr}>{t}{esc(s)}</text>')

    def line(self, x1, y1, x2, y2, stroke=NAVY, w=0.6, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{w}"{d}/>')

    def rect(self, x, y, w, h, fill, stroke="none", tip=None, extra=""):
        t = f"<title>{esc(tip)}</title>" if tip else ""
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{max(h, 0):.1f}" fill="{fill}" stroke="{stroke}" stroke-width="0.5"{extra}>{t}</rect>')

    def circle(self, x, y, r, fill, stroke=NAVY, tip=None):
        t = f"<title>{esc(tip)}</title>" if tip else ""
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="0.7">{t}</circle>')

    def render(self):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}" font-family="{FONT}" role="img" aria-label="{esc(self.title)}">'
                f'<rect width="{self.w}" height="{self.h}" fill="#ffffff"/>' + "".join(self.el) + "</svg>")


def ticks(lo, hi, n=5):
    if hi <= lo:
        hi = lo + 1.0
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((1, 2, 2.5, 5, 10), key=lambda m: abs(m * mag - raw)) * mag
    t0 = math.ceil(lo / step - 1e-9) * step
    out = []
    while t0 <= hi + 1e-9:
        out.append(round(t0, 10))
        t0 += step
    return out


def xaxis(s, x0, x1, y, lo, hi, label, n=5):
    sc = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)   # noqa: E731
    s.line(x0, y, x1, y)
    for t in ticks(lo, hi, n):
        s.line(sc(t), y, sc(t), y + 4)
        s.text(sc(t), y + 16, num(t, 2), 10, "middle")
    s.text((x0 + x1) / 2, y + 32, label, 11, "middle")
    return sc


def yaxis(s, x, y0, y1, lo, hi, label, n=5):
    sc = lambda v: y0 - (v - lo) / (hi - lo) * (y0 - y1)   # noqa: E731
    s.line(x, y0, x, y1)
    for t in ticks(lo, hi, n):
        s.line(x - 4, sc(t), x, sc(t))
        s.text(x - 7, sc(t) + 3.5, num(t, 2), 10, "end")
    s.text(x - 40, (y0 + y1) / 2, label, 11, "middle", rot=-90)
    return sc


def key(s, x, y, entries, title=None):
    """entries: [(label, colour, kind)] kind in filled / open / line / box / dash."""
    if title:
        s.text(x, y, title, 10, weight="bold")
        y += 14
    for lab, colr, kind in entries:
        if kind == "box":
            s.rect(x, y - 8, 10, 10, colr)
        elif kind in ("line", "dash"):
            s.line(x, y - 3, x + 12, y - 3, colr, 1.6, "4 3" if kind == "dash" else None)
        else:
            s.circle(x + 5, y - 3, 3.6, colr if kind == "filled" else "#ffffff", colr)
        s.text(x + 17, y, lab, 10)
        y += 14
    return y


def key_h(s, x, y, entries, title=None):
    """Legend in one row (below a plot). entries: [(label, colour, kind)]."""
    if title:
        s.text(x, y, title + ":", 10, weight="bold")
        x += 7 * len(title) + 14
    for lab, colr, kind in entries:
        s.circle(x + 5, y - 3, 3.6, colr if kind == "filled" else "#ffffff", colr)
        s.text(x + 14, y, lab, 10)
        x += 14 + 6.2 * len(lab) + 16
    return x


def svg_forest(rows, title, xlabel, series):
    """rows: list of dict(label, id, target, <series>: (mean, halfwidth, at_target)). series: [(name, colour)].
    Filled mark = CI half-width at or below the 10 % target; open = above."""
    n, k = len(rows), len(series)
    rh = 13 if k == 1 else 9 * k + 5
    left, top, right = 150, 46, 28
    w, h = 720, top + n * rh + 96
    s = Svg(w, h, title)
    s.text(8, 18, title, 13, weight="bold")
    s.text(8, 34, "point = mean dosage over fish; bar = 95 % interval (cluster-robust, families as clusters); dosage is not copy number", 10, fill=GREY)
    vals = [r[nm][0] + r[nm][1] for r in rows for nm, _ in series if r.get(nm) and np.isfinite(r[nm][0])]
    hi = max(vals) * 1.03 if vals else 1.0
    sc = xaxis(s, left, w - right, top + n * rh + 6, 0.0, hi, xlabel)
    for i, r in enumerate(rows):
        y0 = top + i * rh
        if i % 2 == 0:
            s.rect(0, y0, w, rh, "#f6f8f9")
        s.add(f'<a href="#" onclick="go(\'{r["id"]}\');return false;">')
        s.text(left - 6, y0 + rh / 2 + 3.5, r["label"], 9.5, "end", tip=r.get("tip"))
        s.add("</a>")
        for j, (nm, colr) in enumerate(series):
            v = r.get(nm)
            if not v or not np.isfinite(v[0]):
                continue
            y = y0 + (j + 0.5) * rh / k
            s.line(sc(max(v[0] - v[1], 0)), y, sc(v[0] + v[1]), y, colr, 1.2)
            s.circle(sc(v[0]), y, 3.0, colr if v[2] else "#ffffff", colr, tip=f'{r["label"]} | {nm}: mean {v[0]:.3f}, half-width {v[1]:.3f}')
    ent = [(f"{nm}: interval at or below the 10 % target", colr, "filled") for nm, colr in series] + [(f"{nm}: interval above the target", colr, "open") for nm, colr in series]
    yk = top + n * rh + 54
    for i, e in enumerate(ent):
        key(s, 12 + (i % 2) * 340, yk + (i // 2) * 14, [e])
    s.h = int(yk + (len(ent) + 1) // 2 * 14 + 6)
    return s.render()


def svg_curves(title, sub, series, xlabel, ylabel, xmax, marks=()):
    """series: [(name, colour, kind, [(x, y)])] kind line / dash / point; marks: [(x, y, label, colour)]."""
    w, h, left, right, top, bot = 560, 360, 62, 20, 50, 300
    s = Svg(w, h, title)
    s.text(8, 18, title, 13, weight="bold")
    s.text(8, 34, sub, 10, fill=GREY)
    sx = xaxis(s, left, w - right, bot, 0, xmax, xlabel, 6)
    sy = yaxis(s, left, bot, top, 0, 1.0, ylabel)
    for nm, colr, kind, pts in series:
        pts = [(x, y) for x, y in pts if x <= xmax]
        if kind == "point":
            for x, y in pts:
                s.circle(sx(x), sy(y), 4.2, colr, colr, tip=f"{nm}: n = {x}, {y:.3f}")
        else:
            d = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pts))
            s.add(f'<path d="{d}" fill="none" stroke="{colr}" stroke-width="1.6"' + (' stroke-dasharray="5 3"' if kind == "dash" else "") + "/>")
    for x, y, lab, colr in marks:
        s.text(sx(x) + 7, sy(y) - 6, lab, 10, fill=colr)
    key(s, left + 12, top + 10, [(nm, colr, {"point": "filled", "line": "line", "dash": "dash"}[kind]) for nm, colr, kind, _ in series])
    return s.render()


def svg_stack(title, sub, rows, parts, xlabel):
    """rows: [(label, {part: share})]; parts: [(name, colour)]. Horizontal bars split by part, values printed."""
    left, top, rh = 250, 52, 22
    w, h = 720, top + len(rows) * rh + 58 + 16 * len(parts)
    s = Svg(w, h, title)
    s.text(8, 18, title, 13, weight="bold")
    s.text(8, 34, sub, 10, fill=GREY)
    sc = xaxis(s, left, w - 24, top + len(rows) * rh + 4, 0, 1.0, xlabel)
    for i, (lab, d) in enumerate(rows):
        y = top + i * rh
        s.text(left - 6, y + 14, lab, 10, "end")
        x = 0.0
        for nm, colr in parts:
            v = d.get(nm)
            if v is None or not np.isfinite(v):
                continue
            s.rect(sc(x), y + 3, sc(x + v) - sc(x), rh - 6, colr, tip=f"{lab} | {nm}: {v:.3f}")
            if v >= 0.07:
                s.text(sc(x + v / 2), y + 15, f"{v:.2f}", 9.5, "middle", fill="#ffffff" if colr not in (COL["residual"], COL["upper"]) else NAVY)
            x += v
    key(s, 12, top + len(rows) * rh + 54, [(nm, colr, "box") for nm, colr in parts])
    return s.render()


def svg_matrix(title, sub, rlab, clab, val, txt, colour="#2a9d8f", links=None, cell=(70, 20), left=260):
    """Grid: val in 0..1 sets the fill strength (NaN = not computed, hatched grey); txt printed in the cell."""
    cw, ch = cell
    top = 64
    w, h = left + cw * len(clab) + 16, top + ch * len(rlab) + 16
    s = Svg(w, h, title)
    s.text(8, 18, title, 13, weight="bold")
    s.text(8, 34, sub, 10, fill=GREY)
    r_, g_, b_ = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
    for j, c in enumerate(clab):
        s.text(left + j * cw + cw / 2, top - 8, c, 10, "middle", weight="bold")
    for i, r in enumerate(rlab):
        s.text(left - 6, top + i * ch + ch / 2 + 3.5, r, 10, "end")
        for j in range(len(clab)):
            v = val[i][j]
            x, y = left + j * cw, top + i * ch
            if v is None or not np.isfinite(v):
                s.rect(x, y, cw - 2, ch - 2, "#f1f3f4", "#d5dadd", tip=f"{r} | {clab[j]}: {txt[i][j]}")
                s.text(x + cw / 2, y + ch / 2 + 3, txt[i][j], 8.5, "middle", fill=GREY)
                continue
            a = 0.08 + 0.92 * float(v)
            fill = f"rgb({int(255 - (255 - r_) * a)},{int(255 - (255 - g_) * a)},{int(255 - (255 - b_) * a)})"
            if links:
                s.add(f'<a href="#" onclick="{links[i][j]};return false;">')
            s.rect(x, y, cw - 2, ch - 2, fill, "#d5dadd", tip=f"{r} | {clab[j]}: {txt[i][j]}")
            s.text(x + cw / 2, y + ch / 2 + 3.5, txt[i][j], 9.5, "middle", fill="#ffffff" if a > 0.6 else NAVY)
            if links:
                s.add("</a>")
    return s.render()


def svg_strip(title, sub, cats, ylabel, band=None, width=560):
    """cats: [(category label, [(value, colour, tip)])]; band: (mean, halfwidth) drawn as a line and a shaded interval."""
    left, top, bot = 62, 50, 250
    w, h = width, 296
    s = Svg(w, h, title)
    s.text(8, 18, title, 12.5, weight="bold")
    s.text(8, 34, sub, 10, fill=GREY)
    allv = [v for _, pts in cats for v, _, _ in pts]
    hi = max(allv + ([band[0] + band[1]] if band else [])) * 1.08 if allv else 1.0
    hi = hi if hi > 0 else 1.0
    sy = yaxis(s, left, bot, top, 0, hi, ylabel)
    cw = (w - left - 16) / max(len(cats), 1)
    if band:
        s.rect(left, sy(band[0] + band[1]), w - left - 16, sy(max(band[0] - band[1], 0)) - sy(band[0] + band[1]), "#eef1f3")
        s.line(left, sy(band[0]), w - 16, sy(band[0]), GREY, 0.8, "4 3")
        s.text(w - 18, sy(band[0]) - 4, f"mean of all fish {band[0]:.2f} (band = 95 % interval)", 9, "end", fill=GREY)
    s.line(left, bot, w - 16, bot)
    for i, (lab, pts) in enumerate(cats):
        cx = left + (i + 0.5) * cw
        s.text(cx, bot + 14, lab, 9.5, "middle")
        for j, (v, colr, tip) in enumerate(sorted(pts)):
            off = ((j % 5) - 2) * min(4.0, cw / 8)
            s.circle(cx + off, sy(v), 3.2, colr, colr, tip=tip)
    return s


def svg_domains(title, length, doms, motifs=()):
    """Protein track, one lane per domain type (overlapping annotations stay visible): doms [(type, start, end, id)]."""
    w, left, right = 560, 118, 12
    types = sorted({d[0] for d in doms})
    pal = ["#6b4fa0", "#8c6d31", "#b5477d", "#4c6a78", "#7a8f3a", "#9c5a3c", "#5a5fa8", "#8a949b"]
    h = 46 + 15 * len(types) + 16
    s = Svg(w, h, title)
    s.text(8, 16, title, 11.5, weight="bold")
    s.text(8, 30, "one lane per domain type (reference annotation); click a bar for the domain instance", 9, fill=GREY)
    L = max(float(length) if length and np.isfinite(length) else 0.0, max([d[2] for d in doms], default=1.0))
    sc = lambda v: left + v / L * (w - left - right)   # noqa: E731
    for k, t in enumerate(types):
        y = 40 + 15 * k
        s.text(left - 6, y + 9, t, 9.5, "end")
        s.rect(left, y + 4, w - left - right, 3, LIGHT)
        for t2, a, b, i in doms:
            if t2 == t:
                s.add(f'<a href="#" onclick="go(\'{oid(i)}\');return false;">')
                s.rect(sc(a), y, max(sc(b) - sc(a), 1.5), 11, pal[k % len(pal)], tip=f"{t} {int(a)}-{int(b)} | {i}")
                s.add("</a>")
    yb = 40 + 15 * len(types) + 10
    s.text(left, yb, "1", 9, fill=GREY)
    s.text(w - right, yb, f"{int(L)} aa", 9, "end", fill=GREY)
    return s.render()


# ---------------------------------------------------------------------------------------------- HTML
def table(df, tid, rowid=None, links=None, g=None, caption=None, maxh=420, nd=3, cls="", rowprefix=""):
    """HTML table. rowid: column whose value gives the row its object id; links: {column: function value -> target html id}."""
    links = links or {}
    head = "".join(f'<th onclick="sortTable(\'{tid}\',{i})" title="sort">{esc(c)}</th>' for i, c in enumerate(df.columns))
    body = []
    for row in df.itertuples(index=False):
        rid = f' id="{rowprefix}{oid(row[list(df.columns).index(rowid)])}"' if rowid else ""
        tds = []
        for c, v in zip(df.columns, row):
            sv = esc(num(v, nd))
            tgt = links[c](v) if (c in links and sv) else None
            if tgt:
                sv = f'<a href="#" onclick="go(\'{tgt}\');return false;">{sv}</a>'
            tds.append(f"<td>{sv}</td>")
        body.append(f"<tr{rid}>{''.join(tds)}</tr>")
    ga = f' data-g="{esc(g)}"' if g else ""
    cap = f'<div class="cap">{esc(caption)}</div>' if caption else ""
    return (f'<div class="tw {cls}"{ga}>{cap}<div class="btns"><button onclick="copyTable(\'{tid}\')">Copy table (TSV)</button><button onclick="saveTable(\'{tid}\')">Download TSV</button>'
            f'<input class="flt" placeholder="filter rows" oninput="filterTable(\'{tid}\',this.value)" id="flt-{tid}"><span class="msg" id="msg-{tid}"></span></div>'
            f'<div class="scroll" style="max-height:{maxh}px"><table id="{tid}"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div></div>')


def figure(svg, fid, g=None, caption=None):
    ga = f' data-g="{esc(g)}"' if g else ""
    cap = f'<div class="cap">{esc(caption)}</div>' if caption else ""
    return (f'<div class="fw"{ga}><div class="btns"><button onclick="copySvg(\'{fid}\')">Copy figure (SVG)</button><button onclick="saveSvg(\'{fid}\')">Download SVG</button>'
            f'<span class="msg" id="msg-{fid}"></span></div><div class="fig" id="{fid}">{svg}</div>{cap}</div>')


def block(title, body, sources, formula=None, note=None, bid=None):
    f = f'<div class="formula">formula <code>{esc(formula)}</code></div>' if formula else ""
    n = f'<p class="note">{note}</p>' if note else ""
    src = "; ".join(sources)
    i = f' id="{bid}"' if bid else ""
    return f'<section class="block"{i}><h3>{esc(title)}</h3>{f}{n}{body}<div class="src">Source tables: {esc(src)}</div></section>'


def page(pid, title, status, not_measured, blocks):
    nm = "".join(f"<li>{esc(x)}</li>" for x in not_measured)
    return (f'<div class="page" id="page-{pid}"><h2>{esc(title)}</h2><div class="status"><b>PROVISIONAL.</b> {esc(status)}</div>'
            f'<div class="nm"><b>Not measured on this page</b><ul>{nm}</ul></div>{"".join(blocks)}</div>')


CSS = """
:root{--navy:#17252D;--grey:#5b6770;--line:#d5dadd;--bg:#f6f8f9;--teal:#2a9d8f;--amber:#e8a33a}
*{box-sizing:border-box}body{margin:0;font-family:Arial,Helvetica,sans-serif;color:var(--navy);font-size:14px;line-height:1.45;background:#fff}
header{position:sticky;top:0;z-index:5;background:#fff;border-bottom:1px solid var(--line);padding:10px 22px 0}
header h1{font-size:19px;margin:0 0 2px}header .sub{color:var(--grey);font-size:12.5px;margin-bottom:8px}
.bar{display:flex;flex-wrap:wrap;gap:14px;align-items:center;margin-bottom:8px;font-size:13px}
.badge{background:#fff4dc;border:1px solid var(--amber);border-radius:3px;padding:2px 8px;font-weight:bold;font-size:12px}
nav{display:flex;flex-wrap:wrap;gap:2px}nav button{border:1px solid var(--line);border-bottom:none;background:var(--bg);padding:7px 12px;font:inherit;font-size:13px;cursor:pointer;border-radius:4px 4px 0 0;color:var(--navy)}
nav button.on{background:#fff;font-weight:bold;border-top:2px solid var(--navy)}
main{padding:14px 22px 60px;max-width:1280px}.page{display:none}.page.on{display:block}
h2{font-size:17px;margin:6px 0 8px}h3{font-size:14.5px;margin:0 0 6px}
.status{background:#fff4dc;border-left:4px solid var(--amber);padding:7px 10px;font-size:13px;margin-bottom:8px}
.nm{background:var(--bg);border-left:4px solid var(--grey);padding:7px 10px;font-size:13px;margin-bottom:14px}.nm ul{margin:4px 0 0 18px;padding:0}
.block{border:1px solid var(--line);border-radius:5px;padding:12px 14px;margin-bottom:16px}
.formula{font-size:12.5px;color:var(--grey);margin-bottom:6px}code{background:var(--bg);padding:1px 5px;border-radius:3px;font-size:12.5px}
.note{font-size:13px;margin:4px 0 8px}.src{font-size:11.5px;color:var(--grey);margin-top:8px;word-break:break-all}
.btns{display:flex;gap:6px;align-items:center;margin:4px 0}.btns button{font:inherit;font-size:12px;padding:3px 9px;border:1px solid var(--line);background:#fff;border-radius:3px;cursor:pointer}
.btns button:hover{background:var(--bg)}.flt{font:inherit;font-size:12px;padding:3px 6px;border:1px solid var(--line);border-radius:3px;width:150px}.msg{font-size:12px;color:var(--teal)}
.scroll{overflow:auto;border:1px solid var(--line)}table{border-collapse:collapse;font-size:12.5px;width:100%}
th{position:sticky;top:0;background:var(--bg);text-align:left;padding:5px 8px;border-bottom:1px solid var(--line);cursor:pointer;white-space:nowrap}
td{padding:4px 8px;border-bottom:1px solid #eef1f3;vertical-align:top;max-width:420px}tr:hover td{background:#fafbfc}tr.hit td{background:#fff4dc}
.fig{overflow:auto}.fig svg{max-width:100%;height:auto}.cap{font-size:12.5px;color:var(--grey);margin:4px 0}
.detail{display:none;border:1px solid var(--navy);border-radius:5px;padding:12px 14px;margin:10px 0;background:#fff}.detail.on{display:block}
.ids{font-size:12px;color:var(--grey);word-break:break-all}a{color:#1f5f93}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:14px}
[data-g]{display:none}[data-g].gon{display:block}
"""

JS = """
var GROUP='all fish';
function show(p){document.querySelectorAll('.page').forEach(function(e){e.classList.toggle('on',e.id=='page-'+p)});
 document.querySelectorAll('nav button').forEach(function(b){b.classList.toggle('on',b.dataset.p==p)});window.scrollTo(0,0);}
function setGroup(g){GROUP=g;document.querySelectorAll('[data-g]').forEach(function(e){e.classList.toggle('gon',e.dataset.g==g)});
 var s=document.getElementById('gsel');if(s&&s.value!=g)s.value=g;}
function go(id){var e=document.getElementById(id);if(!e)return;var d=e.closest('.detail');
 if(e.classList.contains('detail'))d=e;
 if(d){document.querySelectorAll('.detail.on').forEach(function(x){x.classList.remove('on')});d.classList.add('on');}
 var g=e.closest('[data-g]');if(g&&!g.classList.contains('gon'))setGroup(g.dataset.g);
 var p=e.closest('.page');if(p)show(p.id.replace('page-',''));
 document.querySelectorAll('tr.hit').forEach(function(x){x.classList.remove('hit')});if(e.tagName=='TR')e.classList.add('hit');
 setTimeout(function(){e.scrollIntoView({block:'center'});},30);}
function tsv(id){var t=document.getElementById(id),out=[];t.querySelectorAll('tr').forEach(function(r){if(r.style.display=='none')return;var c=[];
 r.querySelectorAll('th,td').forEach(function(x){c.push(x.innerText.replace(/\\s+/g,' ').trim())});out.push(c.join('\\t'))});return out.join('\\n');}
function put(text,id,what){function ok(){var m=document.getElementById('msg-'+id);if(m){m.textContent=what+' copied';setTimeout(function(){m.textContent=''},1800);}}
 if(navigator.clipboard&&window.isSecureContext){navigator.clipboard.writeText(text).then(ok,function(){fallback(text);ok();});}else{fallback(text);ok();}}
function fallback(text){var a=document.createElement('textarea');a.value=text;document.body.appendChild(a);a.select();try{document.execCommand('copy')}catch(e){}document.body.removeChild(a);}
function save(text,name,type){var b=new Blob([text],{type:type}),a=document.createElement('a');a.href=URL.createObjectURL(b);a.download=name;document.body.appendChild(a);a.click();document.body.removeChild(a);}
function copyTable(id){put(tsv(id),id,'table');}function saveTable(id){save(tsv(id),id+'.tsv','text/tab-separated-values');}
function svgText(id){return document.getElementById(id).querySelector('svg').outerHTML;}
function copySvg(id){put(svgText(id),id,'figure');}function saveSvg(id){save(svgText(id),id+'.svg','image/svg+xml');}
function filterTable(id,q){q=q.toLowerCase();document.getElementById(id).querySelectorAll('tbody tr').forEach(function(r){r.style.display=r.innerText.toLowerCase().indexOf(q)>=0?'':'none'});}
function setFilter(id,q){var f=document.getElementById('flt-'+id);if(f){f.value=q;filterTable(id,q);go(id);}}
function sortTable(id,col){var t=document.getElementById(id),b=t.tBodies[0],rows=Array.prototype.slice.call(b.rows),dir=t.dataset.sc==col&&t.dataset.sd=='1'?-1:1;
 rows.sort(function(x,y){var a=x.cells[col].innerText,c=y.cells[col].innerText,na=parseFloat(a),nc=parseFloat(c);
 if(!isNaN(na)&&!isNaN(nc))return dir*(na-nc);return dir*a.localeCompare(c)});rows.forEach(function(r){b.appendChild(r)});t.dataset.sc=col;t.dataset.sd=dir==1?'1':'0';}
window.addEventListener('DOMContentLoaded',function(){setGroup('all fish');show(document.querySelector('nav button').dataset.p);});
"""


def document(title, sub, pages, groups, body, compare=True):
    """pages: [(id, label)]; groups: list of group names (empty = no repertoire group)."""
    nav = "".join(f'<button data-p="{p}" onclick="show(\'{p}\')">{esc(lab)}</button>' for p, lab in pages)
    opts = ["all fish"] + list(groups) + (["comparison of the groups"] if (groups and compare) else [])
    sel = "".join(f'<option value="{esc(o)}">{esc(o)}</option>' for o in opts)
    gnote = "" if groups else '<span style="color:#5b6770">no repertoire group is defined for this cluster</span>'
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{esc(title)}</title><style>{CSS}</style></head><body>'
            f'<header><h1>{esc(title)}</h1><div class="sub">{esc(sub)}</div><div class="bar"><span class="badge">PROVISIONAL</span>'
            f'<label>Group filter <select id="gsel" onchange="setGroup(this.value)">{sel}</select></label>{gnote}<a href="index.html">population index</a></div><nav>{nav}</nav></header>'
            f'<main>{body}</main><script>{JS}</script></body></html>')
