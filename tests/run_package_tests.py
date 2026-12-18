#!/usr/bin/env python3
"""run_package_tests.py: run each package's own test suite from this repository copy, one process at a time.

Run with no arguments:   python -B tests/run_package_tests.py             (every package of the table)
                         python -B tests/run_package_tests.py L19 L21     (only these lanes)
Options: --timeout <s> (default 300 per command), --min-free-mb <MB> (default 1200: a package is skipped when free memory
is still lower after --wait-s <s> seconds of waiting, default 900; Windows only, elsewhere the check is skipped).

The commands are the ones the lanes use (RESUME_STATE.md of each lane). Each command runs in the package folder
(lanes/<lane>/code). Output goes to test_logs/ (ignored by git); the summary goes to docs/TEST_RESULTS_<date>.tsv.
"""
import datetime, os, re, subprocess, sys, time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = [sys.executable, "-B"]
# lane, package folder, list of commands (argument lists after python), extra PYTHONPATH entries, note
TABLE = [
    ("L07", "lanes/L07_multik_protein_matcher/code", [["-m", "unittest", "discover", "-s", "tests"]], [],
     "the lane ran the files one at a time (106 tests); test_legacy_regression reads legacy scripts by absolute path"),
    ("L09", "lanes/L09_nucleotide_kmer_engine/code", [["-W", "ignore", "-m", "unittest", "discover", "-s", "tests", "-b"]], [],
     "the lane ran the files one at a time (188 tests, over 5 min in total); run per file with -p test_<name>.py"),
    # nkmer 0.4.4: every test file of the package (26 files since 18 Dec 2026, WL142 added test_wl142_commands).
    # One pytest process per file, each under 5 min:  python -B tests/run_package_tests.py L09s
    ("L09s", "lanes/L09_nucleotide_kmer_engine/code",
     [["-W", "ignore", "-m", "pytest", f"tests/{t}.py", "-q", "-p", "no:cacheprovider"] for t in
      ("test_addendum1", "test_closing_fix_2026_12_17", "test_confirm_fix_2026_12_12", "test_crosshap", "test_export",
       "test_export_fix_2026_12_12", "test_fc07b_controls", "test_fc07b_depth", "test_fc07b_depth_cells", "test_fc07b_depth_mechanics",
       "test_fc07b_gate", "test_fc07b_panel", "test_fc07b_stream", "test_fc07c_fixround", "test_fc07e_mapq_bins",
       "test_fc07e_mapq_driver", "test_fc07f_extra_panels", "test_followup", "test_maturity", "test_membership", "test_nkmer",
       "test_report_states", "test_reverify_fix_2026_12_12", "test_wl142_commands", "test_wl70_c11_c19", "test_wl70_result_state")], [],
     "pytest, one file per process; synthetic fixtures and planted fish only (no read set of a fish is opened)"),
]


def free_mb():
    if os.name != "nt":
        return None
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"],
                             capture_output=True, text=True, timeout=60).stdout.strip()
        return int(out) // 1024
    except Exception:
        return None


def summarise(text, rc):
    ran = re.findall(r"Ran (\d+) tests? in ([\d.]+)s", text) or re.findall(r"(\d+) passed(?:, \d+ \w+)* in ([\d.]+)s", text)
    tail = [l for l in text.strip().splitlines()[-6:] if l.strip()]
    status = re.findall(r"^(OK.*|FAILED \(.*\)|=* ?\d+ (?:passed|failed).*)$", text, re.M)
    n = ran[-1][0] if ran else ""
    selftest = re.findall(r"(SELF-TEST (?:PASSED|FAILED)[^;\n]*)", text)
    verdict = status[-1] if status else (selftest[-1] if selftest else ("exit 0" if rc == 0 else f"exit {rc}"))
    return n, verdict, (tail[-1] if tail else "")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opts = sys.argv[1:]
    timeout = int(opts[opts.index("--timeout") + 1]) if "--timeout" in opts else 300
    min_free = int(opts[opts.index("--min-free-mb") + 1]) if "--min-free-mb" in opts else 1200
    wait_s = int(opts[opts.index("--wait-s") + 1]) if "--wait-s" in opts else 900
    args = [a for a in args if not a.isdigit()]
    day = datetime.date.today().isoformat()
    logs = os.path.join(REPO, "test_logs"); os.makedirs(logs, exist_ok=True)
    out_tsv = os.path.join(REPO, "docs", f"TEST_RESULTS_{day}.tsv")
    rows = []
    for lane, folder, cmds, extra, note in TABLE:
        if args and lane not in args:
            continue
        cwd = os.path.join(REPO, *folder.split("/"))
        for i, cmd in enumerate(cmds, 1):
            fm = free_mb()
            t_wait = time.time()
            while fm is not None and fm < min_free and time.time() - t_wait < wait_s:      # wait for memory before skipping
                time.sleep(20)
                fm = free_mb()
            if fm is not None and fm < min_free:
                rows.append([lane, " ".join(["python", "-B"] + cmd), "", "SKIPPED", f"free memory {fm} MB < {min_free} MB", "", note])
                print(f"[{lane}] skipped: free memory {fm} MB"); continue
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
            if extra:
                env["PYTHONPATH"] = os.pathsep.join([p for p in extra if os.path.isdir(p)] + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
            t0 = time.time()
            try:
                p = subprocess.run(PY + cmd, cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8",
                                   errors="replace", timeout=timeout)
                text, rc = p.stdout + "\n" + p.stderr, p.returncode
            except subprocess.TimeoutExpired as e:
                text, rc = f"TIMEOUT after {timeout} s\n" + str(e.stdout or "") + str(e.stderr or ""), -9
            dt = round(time.time() - t0, 1)
            log = os.path.join(logs, f"TEST_{lane}_{i}_{day}.log")
            open(log, "w", encoding="utf-8").write(text)
            n, verdict, last = summarise(text, rc)
            if rc == -9:
                verdict = f"TIMEOUT {timeout} s"
            rows.append([lane, " ".join(["python", "-B"] + cmd), n, verdict, f"{dt} s; free before {fm} MB", os.path.relpath(log, REPO), note])
            print(f"[{lane}] {' '.join(cmd)}: {verdict} ({n} tests, {dt} s)")
    old = []
    if os.path.isfile(out_tsv):
        done = {r[0] for r in rows}
        old = [l.rstrip("\n").split("\t") for l in open(out_tsv, encoding="utf-8").readlines()[1:]]
        old = [r for r in old if r and r[0] not in done]
    with open(out_tsv, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("lane\tcommand (run in the package folder)\ttests_run\tresult\ttime_and_memory\tlog\tnote\n")
        for r in old + rows:
            fh.write("\t".join(str(x) for x in r) + "\n")
    print("wrote", os.path.relpath(out_tsv, REPO))


if __name__ == "__main__":
    main()
