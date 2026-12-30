#!/usr/bin/env python3
"""sync_from_lanes.py: copy the code of the WL12 lanes into this repository (a snapshot; the lanes stay the working copies).

Run with no arguments from anywhere:   python -B tools/sync_from_lanes.py            (copies, writes SYNC_MANIFEST.tsv)
                                       python -B tools/sync_from_lanes.py --dry-run  (prints what would change, writes nothing)

What it copies: code, tests and small fixtures of each lane in TABLE below. Never RESULTS, never a file over 5 MB, never a
file that matches a secret pattern (key, token, password, e-mail address), never the folders listed as excluded (real-data
cuts of unpublished assemblies: see docs/PRE_PUBLICATION_CHECK.md). Files under a destination that are no longer in the
source selection are removed (the destination mirrors the lane). Nothing is ever written into a lane folder.

It also rewrites the block between the SYNC markers in README.md (sync date, fix-round notes) and writes SYNC_MANIFEST.tsv
(source path, repo path, sha256, source mtime, lane, package version, note).
"""
import argparse, datetime, fnmatch, hashlib, os, re, shutil, sys

# ----------------------------------------------------------------------------------------------------------------------
# THE TABLE: lane source folder -> repo destination, include / exclude globs (paths relative to the source folder, '/')
# ----------------------------------------------------------------------------------------------------------------------
WL = r"F:\data\_WL_GFC_SD_closure_2026-11-29"
STATUS_DIR = r"F:\data\_WORK_CONTROL\agent_status"
TOOL = "KWeave"
INCLUDE_DEFAULT = ["*.py", "*.json", "*.tsv", "*.gff3", "*.gff", "*.bed", "*.nwk", "*.treefile", "*.faa", "*.fa", "*.sh",
                   "*.md", "*.txt", "*.toml", "*.yml", "*.yaml"]
EXCLUDE_DEFAULT = ["*__pycache__*", "*.pyc", "*.bak", "*.bak_*", "*.bak*", ".pytest_cache*", "RESULTS/*", "*/RESULTS/*",
                   "*.npy", "*.npz", "*.pdf", "*.png", "*.log", "*.zip", "*.gz", "*.bam", "*.cram", "*.bai", "*.crai"]
TABLE = [
    # lane id, source folder (lane code), repo destination, version (file, regex) or None, extra excludes, agent status files
    dict(lane="L09", src=WL + r"\L09_nucleotide_kmer_engine\code", dst="lanes/L09_nucleotide_kmer_engine/code",
         package="nkmer", version=("nkmer/__init__.py", r'__version__\s*=\s*"([^"]+)"'), exclude=[],
         status=["STATUS_nkmer_MAPQ_bins.md"]),
    dict(lane="L07", src=WL + r"\L07_multik_protein_matcher\code", dst="lanes/L07_multik_protein_matcher/code",
         package="aamultik", version=None,
         exclude=["fixture/real_1to1_regression.faa", "fixture/real_1to1_regression_pairs.tsv"], status=[]),
]
# Files that live in this repository only (written on the branch review-2026-12-08, 8 Dec 2026: result states, default
# follow-up, report, exports and their tests / pilots). The sync never removes or overwrites them. Paths relative to the
# lane destination, '/'.
REPO_ONLY = {
    "L09": ["nkmer/result_state.py", "nkmer/gate_controls.py", "nkmer/followup.py", "nkmer/report.py", "nkmer/export.py", "nkmer/maturity.py", "tests/test_maturity.py",
            "nkmer/__init__.py", "nkmer_cli.py", "tests/test_wl70_c11_c19.py", "tests/test_wl70_result_state.py",
            "tests/test_followup.py", "tests/test_report_states.py", "tests/test_export.py",
            "pilot/wl70_gate_c11_c19.py", "pilot/c19_f1_longread_pass.py", "pilot/wl70_md5_inventory.py",
            "kweave_measure/drawcheck.py", "tests/test_drawcheck.py", "tests/test_draw_warnings.py"],
}
MAX_BYTES = 5 * 1024 * 1024
SECRET_PATTERNS = [r"api[_-]?key\s*[=:]", r"passw(or)?d\s*[=:]", r"\bsecret\s*[=:]", r"\btoken\s*[=:]\s*['\"][A-Za-z0-9]",
                   r"ghp_[A-Za-z0-9]{20,}", r"\bsk-[A-Za-z0-9]{20,}", r"AKIA[0-9A-Z]{16}", r"[Bb]earer\s+[A-Za-z0-9._-]{20,}",
                   r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z0-9.-]*[a-z]{2,}"]
EMAIL_OK = ["noreply@anthropic.com"]
# ----------------------------------------------------------------------------------------------------------------------

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARK_A, MARK_B = "<!-- SYNC:BEGIN (written by tools/sync_from_lanes.py) -->", "<!-- SYNC:END -->"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def matches(rel, globs):
    return any(fnmatch.fnmatch(rel, g) or fnmatch.fnmatch(os.path.basename(rel), g) for g in globs)


def secret_hit(path):
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            text = fh.read()
    except OSError:
        return None
    for pat in SECRET_PATTERNS:
        for m in re.finditer(pat, text):
            if m.group(0) in EMAIL_OK or m.group(0).endswith("@anthropic.com"):
                continue
            return pat
    return None


def lane_version(row):
    if not row["version"]:
        return "no version string"
    f, rx = row["version"]
    p = os.path.join(row["src"], *f.split("/"))
    try:
        m = re.search(rx, open(p, encoding="utf-8").read())
        return m.group(1) if m else "no version string"
    except OSError:
        return "version file missing"


def fix_round_note(row, newest_src_mtime):
    """A fix round counts as possibly running if a status file says 'state: running' or if the lane code changed after
    the newest status file was written."""
    notes, newest_status = [], 0.0
    for name in row["status"]:
        p = os.path.join(STATUS_DIR, name)
        if not os.path.isfile(p):
            continue
        newest_status = max(newest_status, os.path.getmtime(p))
        txt = open(p, encoding="utf-8", errors="ignore").read()
        m = re.search(r"^state:\s*(\S+)", txt, re.M)
        if m and m.group(1).lower() in ("running", "started", "in_progress"):
            notes.append(f"{name}: state {m.group(1)}")
    if row["status"] and newest_status and newest_src_mtime > newest_status + 60:
        notes.append("code changed after the last status file")
    out = []
    if row.get("note"):
        out.append(row["note"])
    if notes:
        out.append("snapshot taken while a fix round (or its verification) was running: resync before use ("
                   + "; ".join(notes) + ")")
    return " | ".join(out)


def select(row):
    keep, skipped = [], []
    src = row["src"]
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d not in ("__pycache__", ".pytest_cache", "RESULTS", ".git")]
        for fn in files:
            p = os.path.join(root, fn)
            rel = os.path.relpath(p, src).replace("\\", "/")
            if not matches(rel, INCLUDE_DEFAULT):
                skipped.append((rel, "not a code / fixture type")); continue
            if matches(rel, EXCLUDE_DEFAULT + row["exclude"]):
                skipped.append((rel, "excluded by table")); continue
            if os.path.getsize(p) > MAX_BYTES:
                skipped.append((rel, "over 5 MB")); continue
            hit = secret_hit(p)
            if hit:
                skipped.append((rel, "secret pattern " + hit)); continue
            keep.append((rel, p))
    return sorted(keep), sorted(skipped)


def update_readme(date, notes, dry):
    p = os.path.join(REPO, "README.md")
    if not os.path.isfile(p):
        return
    txt = open(p, encoding="utf-8").read()
    if MARK_A not in txt or MARK_B not in txt:
        return
    lines = [MARK_A, f"> **Snapshot.** This repository is a snapshot of the WL12 lane code taken on {date} by "
             "`tools/sync_from_lanes.py`. The lanes under `F:\\data\\_WL_GFC_SD_closure_2026-11-29\\` stay the working copies "
             "until the author decides otherwise. File-by-file provenance: `SYNC_MANIFEST.tsv`."]
    for lane, note in notes:
        lines.append(f"> **{lane}: {note}.**")
    lines.append(MARK_B)
    new = txt[:txt.index(MARK_A)] + "\n".join(lines) + txt[txt.index(MARK_B) + len(MARK_B):]
    if new != txt and not dry:
        open(p, "w", encoding="utf-8", newline="\n").write(new)


# evidence table: lane id, lane folder, include globs (relative to the lane folder), exclude globs
# (L09 cohort reports and CC tables are population results with sample identifiers: not copied)
EVIDENCE = [
    ("L09", "L09_nucleotide_kmer_engine",
     ["RECEIPT_*", "RESULTS/RECEIPT_*", "VERIFY_*/VERIFY_REPORT_*"], ["*cohort*", "*_CC_*"]),
    ("L07", "L07_multik_protein_matcher",
     ["RESULTS/RECEIPT_*", "RESULTS/otosynteny_*/OTO_*control*"], []),
]


# ----------------------------------------------------------------------------------------------------------------------
# DEVELOPMENT EVIDENCE (author rule of 1 Dec 2026: each step's supporting code, known-answer tests and figures belong in the
# tool's repo). Small text evidence only (receipts, verifier reports, test outputs, planted / NEG- / POS- control and
# regression tables), each under 1 MB, copied to docs/dev_evidence/<lane folder>/; figures are listed in INDEX.md by path.
# Results data (per-family tables, decompositions, cohort tables) are not copied.
# ----------------------------------------------------------------------------------------------------------------------
EV_MAX = 1024 * 1024
EV_TYPES = ["*.md", "*.txt", "*.tsv", "*.json"]
EV_FIG = ["*.pdf", "*.png", "*.svg"]


def sync_evidence(dry, rows, counts):
    base = os.path.join(REPO, "docs", "dev_evidence")
    index = ["# Development evidence", "",
             "Small text evidence of each development step, copied from the WL12 lanes by `tools/sync_from_lanes.py` (receipts,",
             "verifier reports, test outputs, planted / NEG- / POS- control and regression tables; each file under 1 MB). Results",
             "data are not copied. Figures are listed by their lane path only. The receipts give the state of each step; nothing",
             "here upgrades it. Labels CHECK / TEST in file names mean check runs, not runs of record.", ""]
    for lane, folder, inc, exc in EVIDENCE:
        root = os.path.join(WL, folder)
        dst = os.path.join(base, folder)
        wanted, copied, figs = set(), [], []
        for r, ds, fs in os.walk(root):
            ds[:] = [x for x in ds if x not in ("code", "SOURCES", "__pycache__", ".git")]
            for fn in fs:
                p = os.path.join(r, fn); rel = os.path.relpath(p, root).replace("\\", "/")
                if matches(rel, EV_FIG) and matches(rel, ["*RESULTS/*", "*VERIFY*"]):
                    figs.append((rel, os.path.getsize(p))); continue
                if not matches(rel, EV_TYPES) or not any(fnmatch.fnmatch(rel, g) for g in inc):
                    continue
                if any(fnmatch.fnmatch(rel, g) for g in exc) or os.path.getsize(p) > EV_MAX or secret_hit(p):
                    continue
                d = os.path.join(dst, *rel.split("/"))
                wanted.add(os.path.normcase(d))
                h = sha256(p)
                state = "NEW" if not os.path.isfile(d) else ("SAME" if sha256(d) == h else "CHANGED")
                counts[state] += 1
                if state != "SAME":
                    print(f"   {state:8s} docs/dev_evidence/{folder}/{rel}")
                    if not dry:
                        os.makedirs(os.path.dirname(d), exist_ok=True); shutil.copy2(p, d)
                mt = datetime.datetime.fromtimestamp(os.path.getmtime(p)).strftime("%Y-%m-%d %H:%M:%S")
                rows.append([p, f"docs/dev_evidence/{folder}/{rel}", h, mt, lane, "dev evidence", ""])
                copied.append((rel, os.path.getsize(p)))
        if os.path.isdir(dst):
            for r, _, fs in os.walk(dst):
                for fn in fs:
                    d = os.path.join(r, fn)
                    if os.path.normcase(d) not in wanted:
                        counts["REMOVED"] += 1; print(f"   REMOVED  {os.path.relpath(d, REPO)}")
                        if not dry:
                            os.remove(d)
        print(f"[{lane}] dev evidence: {len(copied)} files, {len(figs)} figures listed")
        index += [f"## {lane}: `{folder}`", "", "| copied file | KB |", "|---|---|"]
        index += [f"| [`{rel}`]({folder}/{rel}) | {max(1, round(s / 1024))} |" for rel, s in sorted(copied)]
        if figs:
            index += ["", "Figures (not copied; lane path under `" + WL + "\\" + folder + "\\`):", ""]
            index += [f"- `{rel}` ({round(s / 1024)} KB)" for rel, s in sorted(figs)]
        index.append("")
    if not dry:
        os.makedirs(base, exist_ok=True)
        open(os.path.join(base, "INDEX.md"), "w", encoding="utf-8", newline="\n").write("\n".join(index))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="print what would change; write nothing")
    ap.add_argument("--lane", action="append", help="only these lane ids (default: every lane of the table)")
    a = ap.parse_args()
    now = datetime.datetime.now()
    date = now.strftime("%Y-%m-%d %H:%M")
    rows, counts, notes = [], {"NEW": 0, "CHANGED": 0, "SAME": 0, "REMOVED": 0, "SKIPPED": 0}, []
    print(f"{TOOL}: sync from lanes -> {REPO}{'  (DRY RUN)' if a.dry_run else ''}")
    for row in TABLE:
        if a.lane and row["lane"] not in a.lane:
            continue
        if not os.path.isdir(row["src"]):
            print(f"[{row['lane']}] SOURCE MISSING {row['src']}"); continue
        keep, skipped = select(row)
        ver = lane_version(row)
        newest = max((os.path.getmtime(p) for _, p in keep), default=0.0)
        note = fix_round_note(row, newest)
        if note:
            notes.append((row["lane"], note))
        dst_root = os.path.join(REPO, *row["dst"].split("/"))
        wanted = set()
        print(f"[{row['lane']}] {row['package']} {ver}: {len(keep)} files selected, {len(skipped)} skipped"
              + (f"\n      NOTE {note}" if note else ""))
        repo_only = REPO_ONLY.get(row["lane"], [])
        for rel in repo_only:
            wanted.add(os.path.normcase(os.path.join(dst_root, *rel.split("/"))))
        for rel, p in keep:
            d = os.path.join(dst_root, *rel.split("/"))
            if rel in repo_only:
                print(f"   repo-only {row['dst']}/{rel}  (kept as it is in the repository; the lane copy is not used)")
                continue
            wanted.add(os.path.normcase(d))
            h = sha256(p)
            state = "NEW" if not os.path.isfile(d) else ("SAME" if sha256(d) == h else "CHANGED")
            counts[state] += 1
            if state != "SAME":
                print(f"   {state:8s} {row['dst']}/{rel}")
                if not a.dry_run:
                    os.makedirs(os.path.dirname(d), exist_ok=True)
                    shutil.copy2(p, d)
            mt = datetime.datetime.fromtimestamp(os.path.getmtime(p)).strftime("%Y-%m-%d %H:%M:%S")
            rows.append([p, f"{row['dst']}/{rel}", h, mt, row["lane"], f"{row['package']} {ver}", note])
        groups = {}
        for rel, why in skipped:
            if matches(rel, ["*__pycache__*", "*.pyc"]):
                continue
            counts["SKIPPED"] += 1
            groups.setdefault((os.path.dirname(rel) or ".", why), []).append(rel)
        for (folder, why), rels in sorted(groups.items()):
            if len(rels) > 3:
                print(f"   skip     {folder}/  {len(rels)} files  ({why})")
            else:
                for rel in rels:
                    print(f"   skip     {rel}  ({why})")
        if os.path.isdir(dst_root):
            for root, _, files in os.walk(dst_root):
                for fn in files:
                    d = os.path.join(root, fn)
                    if os.path.normcase(d) not in wanted:
                        counts["REMOVED"] += 1
                        print(f"   REMOVED  {os.path.relpath(d, REPO)}")
                        if not a.dry_run:
                            os.remove(d)
    if not a.lane:
        sync_evidence(a.dry_run, rows, counts)
    print("summary: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    if a.dry_run:
        print("dry run: nothing written"); return 0
    if not a.lane:
        with open(os.path.join(REPO, "SYNC_MANIFEST.tsv"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write("source_path\trepo_path\tsha256\tsource_mtime\tlane\tpackage_version\tnote\n")
            for r in rows:
                fh.write("\t".join(r) + "\n")
        update_readme(date, notes, a.dry_run)
        print(f"wrote SYNC_MANIFEST.tsv ({len(rows)} rows); README sync block dated {date}")
    else:
        print("partial sync (--lane): SYNC_MANIFEST.tsv and README not rewritten; run once without --lane")
    return 0


if __name__ == "__main__":
    sys.exit(main())
