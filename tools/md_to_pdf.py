#!/usr/bin/env python3
"""md_to_pdf.py: PDF export of the Markdown documents (SPEC.md, MANUAL.md, INTERFACE.md) into docs/.

    python -B tools/md_to_pdf.py                 SPEC.md MANUAL.md INTERFACE.md -> docs/KWeave_<name>.pdf
    python -B tools/md_to_pdf.py FILE.md ...     these files
    python -B tools/md_to_pdf.py --html-only     write docs/_pdf_build/<name>.html and stop

No extra package: a small Markdown subset is converted to HTML here (headings, paragraphs, fenced code, pipe tables,
bullet and numbered lists, inline code, bold, links) and printed by a headless Chromium browser (Edge or Chrome, found
by itself; a private profile folder under docs/_pdf_build, so no open browser window or profile is touched).
"""
import html, os, re, shutil, subprocess, sys

BS = chr(92)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT = ["SPEC.md", "MANUAL.md", "INTERFACE.md"]
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe", "msedge", "google-chrome", "chromium", "chromium-browser"]
CSS = """body{font-family:Arial,Helvetica,sans-serif;font-size:10pt;line-height:1.35;margin:0}
h1{font-size:17pt;margin:0 0 8pt}h2{font-size:13pt;margin:14pt 0 5pt;border-bottom:1px solid #999}h3{font-size:11pt;margin:10pt 0 4pt}
p{margin:0 0 6pt}table{border-collapse:collapse;width:100%;margin:4pt 0 8pt;font-size:8.5pt}
th,td{border:1px solid #888;padding:2pt 4pt;vertical-align:top;text-align:left;word-break:break-word}th{background:#e8e8e8}
code{font-family:Consolas,monospace;font-size:8.5pt;background:#f2f2f2;padding:0 1pt}
pre{background:#f2f2f2;padding:5pt;font-size:8pt;white-space:pre-wrap;word-break:break-word;margin:4pt 0 8pt}pre code{background:none;padding:0}
ul,ol{margin:0 0 6pt 16pt;padding:0}li{margin:0 0 2pt}tr{page-break-inside:avoid}@page{size:A4;margin:16mm 14mm}"""


def inline(t):
    parts = re.split(r"(`[^`]*`)", t)
    out = []
    for p in parts:
        if p.startswith("`") and p.endswith("`") and len(p) >= 2:
            out.append("<code>" + html.escape(p[1:-1].replace(BS + "|", "|")) + "</code>")
        else:
            p = html.escape(p.replace(BS + "|", "|"))
            p = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", p)
            p = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', p)
            out.append(p)
    return "".join(out)


def cells(line):
    return [c.strip() for c in re.split(r"(?<![\\])[|]", line.strip().strip("|"))]


def to_html(md, title):
    L, out, i = md.splitlines(), [], 0
    while i < len(L):
        l = L[i]
        if l.startswith("```"):
            j = i + 1
            while j < len(L) and not L[j].startswith("```"):
                j += 1
            out.append("<pre><code>" + html.escape("\n".join(L[i + 1:j])) + "</code></pre>")
            i = j + 1
        elif re.match(r"#{1,4} ", l):
            n = len(l) - len(l.lstrip("#"))
            out.append(f"<h{n}>{inline(l[n + 1:])}</h{n}>")
            i += 1
        elif l.startswith("|") and i + 1 < len(L) and re.match(r"\|[\s:|-]+\|?$", L[i + 1].strip()):
            out.append("<table><tr>" + "".join(f"<th>{inline(c)}</th>" for c in cells(l)) + "</tr>")
            i += 2
            while i < len(L) and L[i].startswith("|"):
                out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in cells(L[i])) + "</tr>")
                i += 1
            out.append("</table>")
        elif re.match(r"(\s*)([-*]|\d+\.) ", l):
            tag = "ol" if re.match(r"\s*\d+\. ", l) else "ul"
            items = []
            while i < len(L) and (re.match(r"\s*([-*]|\d+\.) ", L[i]) or (L[i].startswith("  ") and L[i].strip() and items)):
                if re.match(r"\s*([-*]|\d+\.) ", L[i]):
                    items.append(re.sub(r"^\s*([-*]|\d+\.) ", "", L[i]))
                else:
                    items[-1] += " " + L[i].strip()
                i += 1
            out.append(f"<{tag}>" + "".join(f"<li>{inline(x)}</li>" for x in items) + f"</{tag}>")
        elif l.strip().startswith("<!--") or not l.strip():
            i += 1
        else:
            j = i
            while j < len(L) and L[j].strip() and not re.match(r"(#{1,4} |```|\||\s*([-*]|\d+\.) )", L[j]):
                j += 1
            out.append("<p>" + inline(" ".join(x.strip() for x in L[i:j])) + "</p>")
            i = max(j, i + 1)
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>{CSS}</style></head><body>" + "\n".join(out) + "</body></html>"


def browser():
    for b in BROWSERS:
        if os.path.isfile(b) or shutil.which(b):
            return b if os.path.isfile(b) else shutil.which(b)
    return None


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")] or DEFAULT
    build = os.path.join(REPO, "docs", "_pdf_build")
    os.makedirs(build, exist_ok=True)
    exe = None if "--html-only" in sys.argv else browser()
    rc = 0
    for a in args:
        src = a if os.path.isabs(a) else os.path.join(REPO, a)
        name = os.path.splitext(os.path.basename(src))[0]
        h = os.path.join(build, name + ".html")
        open(h, "w", encoding="utf-8", newline="\n").write(to_html(open(src, encoding="utf-8").read(), "KWeave " + name))
        if "--html-only" in sys.argv:
            print("wrote", h); continue
        if not exe:
            print("no Chromium browser found: HTML written to", h); rc = 2; continue
        pdf = os.path.join(REPO, "docs", f"KWeave_{name}.pdf")
        p = subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-first-run", "--disable-extensions", "--no-pdf-header-footer",
                            "--user-data-dir=" + os.path.join(build, "profile"), "--print-to-pdf=" + pdf,
                            "file:///" + h.replace("\\", "/")], capture_output=True, text=True, timeout=180)
        ok = os.path.isfile(pdf) and os.path.getsize(pdf) > 1000
        print(("wrote " if ok else "FAILED ") + pdf + (f" ({os.path.getsize(pdf) // 1024} KB)" if ok else f": {p.stderr[-300:]}"))
        rc = rc or (0 if ok else 1)
    shutil.rmtree(os.path.join(build, "profile"), ignore_errors=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
