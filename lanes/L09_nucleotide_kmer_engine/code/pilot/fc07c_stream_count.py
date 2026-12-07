"""Part 2 glue (fix round F-C07c, 2026-12-01), adapted from lane L16 stream_count.py: ONE full decode of one fish's CRAM,
run INSIDE WSL, records read from stdin as 'FLAG<tab>MAPQ<tab>SEQ<tab>QUAL' lines (Windows Python feeds the CRAM bytes to
`samtools view -F 0x900 -T <v1.0 Gar FASTA> - | cut -f2,5,10,11`, see fc07c_cohort_gfc.py count).

DEFAULT MODE (`--mapq-edges 20`, the cohort run of 1 Dec; outputs, file names and RUN_META keys unchanged):
Every primary record (mapped and unmapped; secondary 0x100 + supplementary 0x800 dropped by samtools, as W25 / L16) is
put in ONE of four groups:  N = not duplicate, D = duplicate (flag 0x400)  x  lo = MAPQ < 20, hi = MAPQ >= 20
(MAPQ 255 'not available' goes to lo; unmapped records have MAPQ 0 -> lo). For each base-quality threshold q (default
0 and 20; the engine's own masking readers.mask_low_quality) one worker PROCESS counts the union word list in the four
group streams with the engine's public count_reads() (no cache: the checkpoint is the per-fish folder, written at the
end with RUN_META.json complete = true). Policies are sums of groups (exact: counts are sums over reads):
  duplicates excluded = N_lo + N_hi ; included = + D_lo + D_hi ; MAPQ >= 20 only = the *_hi groups.

  python3 fc07c_stream_count.py --stdin --fish CGA315 --words /mnt/d/.../UNION_words.npy --out /mnt/d/.../fish/CGA315

MAPQ INTERVAL MODE (change request of lane L34, 2026-12-01: `--mapq-edges 1,10,20,30,60`, any list other than `20`):
the same records, the same counting, more groups. The edges are the lower bounds of the intervals after the first, so
1,10,20,30,60 gives MAPQ 0 | 1-9 | 10-19 | 20-29 | 30-59 | >= 60 (labels m0, m1-9, m10-19, m20-29, m30-59, m60+).
Each record goes to exactly ONE group {N,D}_<class>, the class decided in this order:
  1. unmapped        flag 0x4 (whatever its MAPQ field; an unmapped record placed at its mate's position included).
                     A class of its own: in the default mode these records are inside "lo".
     unmapped_m20+   flag 0x4 AND 20 <= MAPQ < 255. Not expected from bwa / samtools (unmapped records carry MAPQ 0),
                     kept apart only because the default rule looks at the MAPQ field alone and would put such a
                     record in "hi": with this class the default arrays are reproduced exactly in every case.
  2. m255            mapped, MAPQ 255 ('mapping quality not available', SAM specification). A class of its own: in
                     the default mode it is inside "lo".
  3. m<lo>-<hi>      mapped, MAPQ inside the interval (the last interval, m60+, ends at 254).
Counting unit, NOT changed by this mode: one RECORD = one primary alignment line of the stream (each read of a pair is
one record; a read is never split between classes; a word that occurs n times in a record adds n, on both strands, as
core.count_read_stream counts). Target and control words are words of the same union list and are counted in the same
records under the same duplicate (N / D) and base-quality (q) dimensions as in the default mode.
Exact sums (written in RUN_META.json as `legacy_map`, only when 20 is one of the edges):
  lo = every interval below 20 + m255 + unmapped ;  hi = every interval from 20 up + unmapped_m20+ .
Files: counts_<group>_q<q>.npy (int32, one count per word of the union list, in its order), RUN_META.json with
mapq_edges, groups, group_definitions, legacy_map, group_records, group_bases (records and bases per group) beside the
totals of the default mode. A folder that holds a store of another mode / other edges / another read source is REFUSED
(a new mode never writes over an existing store: give a new --out). Arrays and RUN_META.json are written to a .tmp name
and renamed; RUN_META.json (complete = true) is written last = the per-fish checkpoint.

  python3 fc07c_stream_count.py --stdin --fish CGA315 --words ... --out /mnt/d/.../mapq_bins/fish/CGA315 --mapq-edges 1,10,20,30,60
`--read-source` (full | regions | regions+unmapped) only LABELS the stream that the caller built (RUN_META, report
lines); the script counts what arrives on stdin.
ANOTHER WORD LIST (`--words` of an extended panels root: the L09 list + additional panels, fc07f_panel_extension.py) is
counted by the same code in both modes; a folder whose store was counted on another word list (RUN_META words_hash) is
REFUSED like a store of another mode.
"""
from __future__ import annotations

import argparse
import bisect
import glob
import json
import multiprocessing as mp
import os
import platform
import queue
import sys
import threading
import time

sys.dont_write_bytecode = True
LINUX = platform.system() == "Linux"


def wsl_path(p):
    return "/mnt/" + p[0].lower() + p[2:].replace("\\", "/")


def here(p):
    return wsl_path(p) if LINUX else p


ENGINE = here(r"F:\data\_WL_GFC_SD_closure_2026-11-29\L09_nucleotide_kmer_engine\code")
sys.path.insert(0, ENGINE)
if LINUX:
    # GLUE SHIM (as lane L16): the WSL Python has no scipy; count_reads() never touches it.
    try:
        import scipy  # noqa: F401
    except ImportError:
        import types

        class _NoScipy(types.ModuleType):
            def __getattr__(self, name):
                raise ImportError(f"scipy is not installed in this WSL Python (needed only for Layer 2: {name})")
        sys.modules["scipy"] = _NoScipy("scipy")
        sys.modules["scipy.sparse"] = _NoScipy("scipy.sparse")
        sys.modules["scipy"].sparse = sys.modules["scipy.sparse"]

import numpy as np  # noqa: E402

import nkmer  # noqa: E402
from nkmer import core  # noqa: E402
from nkmer.cache import CacheReport  # noqa: E402
from nkmer.readers import ReadPolicy, mask_low_quality  # noqa: E402
from nkmer.settings import Settings  # noqa: E402

K = 31
BATCH_READS = 5000
GROUPS = ("N_lo", "N_hi", "D_lo", "D_hi")
MAPQ_SPLIT = 20
READ_SOURCES = ("full", "regions", "regions+unmapped")
LEGACY_POLICY_TEXT = ("samtools view -F 0x900 (primary records, mapped + unmapped); QC-fail 0x200 records counted; "
                      "groups by duplicate flag and MAPQ < / >= 20 (255 -> lo)")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------------------------------------ MAPQ interval classes
def parse_edges(text):
    """'1,10,20,30,60' -> (1, 10, 20, 30, 60): strictly increasing integers in 1..254 (0 is the start of the first
    interval and 255 is a class of its own)."""
    try:
        e = tuple(int(x) for x in str(text).split(",") if x.strip() != "")
    except ValueError:
        raise ValueError(f"--mapq-edges must be integers separated by commas, got {text!r}")
    if not e or any(not 1 <= x <= 254 for x in e) or any(b <= a for a, b in zip(e, e[1:])):
        raise ValueError(f"--mapq-edges must be strictly increasing integers in 1..254, got {text!r}")
    return e


def is_default(edges):
    return tuple(edges) == (MAPQ_SPLIT,)


def interval_labels(edges):
    """Labels of the len(edges) + 1 MAPQ intervals of mapped records: (1, 10) -> ['m0', 'm1-9', 'm10+']."""
    out, lo = [], 0
    for e in edges:
        out.append(f"m{lo}" if e - 1 == lo else f"m{lo}-{e - 1}")
        lo = e
    out.append(f"m{lo}+")
    return out


def class_labels(edges):
    return interval_labels(edges) + ["m255", "unmapped", "unmapped_m20+"]


def group_names(edges):
    if is_default(edges):
        return list(GROUPS)
    return [f"{d}_{c}" for d in ("N", "D") for c in class_labels(edges)]


def group_definitions(edges):
    labs, d, lo = interval_labels(edges), {}, 0
    for lab, hi in zip(labs, list(edges) + [255]):
        d[lab] = f"mapped (flag 0x4 not set), {lo} <= MAPQ <= {hi - 1}"
        lo = hi
    d["m255"] = "mapped, MAPQ 255 (not available); inside 'lo' in the default mode"
    d["unmapped"] = "flag 0x4, MAPQ field < 20 or 255; inside 'lo' in the default mode"
    d["unmapped_m20+"] = "flag 0x4 with 20 <= MAPQ field < 255 (not expected); inside 'hi' in the default mode"
    return d


def legacy_map(edges):
    """{default group: [groups of the interval mode]} with exact sums, or None when 20 is not an edge (then the
    default lo / hi split cannot be rebuilt from the intervals)."""
    if MAPQ_SPLIT not in edges:
        return None
    labs = interval_labels(edges)
    n_lo = list(edges).index(MAPQ_SPLIT) + 1
    lo, hi = labs[:n_lo] + ["m255", "unmapped"], labs[n_lo:] + ["unmapped_m20+"]
    return {f"{d}_{s}": [f"{d}_{c}" for c in part] for d in ("N", "D") for s, part in (("lo", lo), ("hi", hi))}


def class_table(edges):
    """(class of a MAPPED record by MAPQ 0..255 as a list of 256 labels)."""
    labs = interval_labels(edges)
    return [labs[bisect.bisect_right(edges, m)] for m in range(255)] + ["m255"]


def classify(flag, mapq, edges, table=None):
    """Group of one record. Default edges (20): the four groups of the cohort run, by the MAPQ field alone."""
    d = "D" if flag & 0x400 else "N"
    if is_default(edges):
        return d + ("_hi" if MAPQ_SPLIT <= mapq < 255 else "_lo")
    if flag & 0x4:
        return d + ("_unmapped_m20+" if MAPQ_SPLIT <= mapq < 255 else "_unmapped")
    return d + "_" + (table or class_table(edges))[mapq]


def check_out_folder(out, groups, edges, read_source, words_hash=None):
    """A new mode / another word list never writes over an existing store. Returns the reason for a refusal, or ''."""
    mine = {f"counts_{g}_q" for g in groups}
    other = sorted(os.path.basename(p) for p in glob.glob(os.path.join(out, "counts_*_q*.npy"))
                   if os.path.basename(p).rsplit("_q", 1)[0] + "_q" not in mine)
    if other:
        return f"{out} holds count arrays of another group set ({', '.join(other[:4])} ...): give a new --out folder"
    try:
        old = json.load(open(os.path.join(out, "RUN_META.json")))
    except (OSError, ValueError):
        return ""
    if list(old.get("groups", [])) != list(groups) or old.get("read_source", "full") != read_source or \
            list(old.get("mapq_edges", [MAPQ_SPLIT])) != list(edges):
        return (f"{out} holds a store with groups {old.get('groups')} / read source {old.get('read_source')}; this call is "
                f"{list(groups)} / {read_source}: give a new --out folder")
    if words_hash is not None and old.get("words_hash") != words_hash:
        return (f"{out} holds a store counted on another word list ({old.get('n_words')} words, words_hash "
                f"{str(old.get('words_hash'))[:12]}...; this call {words_hash[:12]}...): give a new --out folder")
    return ""


# ------------------------------------------------------------------------------------------------ counting
def _worker(q, ks, src, inq, outq, groups=GROUPS, read_source="full"):
    try:
        sub = {g: queue.Queue(maxsize=8) for g in groups}
        res, ended = {}, {g: False for g in groups}

        def it(g):
            while True:
                b = sub[g].get()
                if b is None:
                    ended[g] = True
                    return
                yield core.ReadBatch(*b)

        # Interval mode: ONE word index per worker, shared (read-only) by the group threads, and core.count_read_stream
        # per group: the two calls count_reads() makes when it has no cache. With count_reads() every group would build
        # its own index (about 70 MB for 1.54 M words: 16-18 groups x 2 workers = about 2.5 GB in the WSL VM).
        shared = None if tuple(groups) == GROUPS else core.KmerIndex(ks)

        def run(g):
            try:
                if shared is None:
                    res[g] = nkmer.count_reads(ks, K, lambda: it(g), cache_dir=None, source_id=f"{src}|group={g}",
                                               settings=Settings(threads=1), policy=ReadPolicy(q, 0x900, True, "both"),
                                               read_source=read_source, log=log)
                else:
                    c, n_reads, n_bases = core.count_read_stream(it(g), K, shared, Settings(threads=1).read_batch_bp, 1)
                    rep = CacheReport("reads", f"{src}|group={g}", K, int(ks.size), 0, int(ks.size),
                                      note=f"{n_reads:,} reads, {n_bases:,} bases; policy {ReadPolicy(q, 0x900, True, 'both').key()}; "
                                           f"read_source {read_source}")
                    log(rep.line())
                    res[g] = (c, rep)
            except Exception as e:  # noqa: BLE001
                res[g] = e
            finally:
                while not ended[g]:
                    if sub[g].get() is None:
                        ended[g] = True

        th = {g: threading.Thread(target=run, args=(g,), daemon=True) for g in groups}
        for t in th.values():
            t.start()
        while True:
            item = inq.get()
            if item is None:
                break
            sub[item[0]].put(item[1:])
        for g in groups:
            sub[g].put(None)
        for t in th.values():
            t.join()
        errs = {g: repr(r) for g, r in res.items() if isinstance(r, Exception)}
        if errs:
            outq.put((q, None, repr(errs)))
            return
        outq.put((q, {g: (res[g][0].astype(np.int32), res[g][1].line()) for g in groups}, None))
    except Exception as e:  # noqa: BLE001
        outq.put((q, None, repr(e)))


def batches_for(recs, qs):
    out = {}
    for q in qs:
        if q == 0:
            seqs = [s for s, _ in recs]
            out[q] = core.ReadBatch(b"N".join(seqs), len(seqs), sum(len(s) for s in seqs))
        else:
            out[q] = next(mask_low_quality(recs, q, 33, batch_reads=10 ** 12))
    return out


def save_array(path, arr):
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        np.save(fh, arr)
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fish", required=True)
    ap.add_argument("--words", required=True, help="uint64 .npy of canonical 31-mers (sorted unique)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--qs", default="0,20")
    ap.add_argument("--source-id", required=True)
    ap.add_argument("--stdin", action="store_true")
    ap.add_argument("--max-records", type=int, default=0)
    ap.add_argument("--mapq-edges", default=str(MAPQ_SPLIT),
                    help="lower bounds of the MAPQ intervals after the first; default 20 = the four groups of the cohort run; "
                         "1,10,20,30,60 = 0 | 1-9 | 10-19 | 20-29 | 30-59 | >= 60, plus the classes m255 and unmapped")
    ap.add_argument("--read-source", default="full", choices=READ_SOURCES, help="label of the stream built by the caller")
    a = ap.parse_args(argv)
    qs = [int(x) for x in a.qs.split(",")]
    try:
        edges = parse_edges(a.mapq_edges)
    except ValueError as e:
        sys.exit(str(e))
    default = is_default(edges)
    groups = group_names(edges)
    ks = np.load(a.words).astype(np.uint64)
    if not (np.unique(ks).size == ks.size and (np.diff(ks.astype(np.uint64)) > 0).all()):
        sys.exit("word list must be sorted unique canonical integers")
    os.makedirs(a.out, exist_ok=True)
    words_hash = core.kmer_set_hash(ks, K)
    why = check_out_folder(a.out, groups, edges, a.read_source, words_hash)
    if why:
        sys.exit("REFUSED: " + why)
    meta = dict(fish=a.fish, n_words=int(ks.size), words=a.words, words_hash=words_hash, source_id=a.source_id,
                qs=qs, groups=list(groups), mapq_split=MAPQ_SPLIT, started=time.strftime("%Y-%m-%d %H:%M:%S"),
                python=f"{platform.system()} {sys.version.split()[0]} numpy {np.__version__}", read_source=a.read_source,
                policy_text=LEGACY_POLICY_TEXT)
    if not default:
        del meta["mapq_split"]
        meta.update(legacy_split=MAPQ_SPLIT, mapq_edges=list(edges), group_definitions=group_definitions(edges), legacy_map=legacy_map(edges),
                    legacy_map_note=("exact: default group = sum of the listed groups, word by word" if legacy_map(edges) else
                                     "20 is not an edge: the default lo / hi groups cannot be rebuilt from this store"),
                    counting_unit="one record = one primary alignment line (-F 0x900); each record in exactly one group; "
                                  "same unit as the default mode",
                    policy_text="samtools view -F 0x900 (primary records, mapped + unmapped); QC-fail 0x200 records counted; "
                                "groups by duplicate flag x class: unmapped (flag 0x4) first, then MAPQ 255, then the MAPQ "
                                f"intervals with lower bounds 0,{','.join(map(str, edges))}")
    table = None if default else class_table(edges)
    ctx = mp.get_context("fork" if LINUX else "spawn")
    outq = ctx.Queue()
    inqs = {q: ctx.Queue(maxsize=8) for q in qs}
    procs = {q: ctx.Process(target=_worker, args=(q, ks, a.source_id, inqs[q], outq, tuple(groups), a.read_source), daemon=True)
             for q in qs}
    for p in procs.values():
        p.start()
    log("start", a.fish, "words", ks.size, "qs", qs, "groups", len(groups), "mapq edges", list(edges), "read source", a.read_source)
    t0 = time.time()
    stream = sys.stdin.buffer
    n = dict(records=0, bases=0, duplicates=0, unmapped=0, qcfail=0, no_quality=0, mapq_ge20=0, mapq255=0, no_seq=0)
    buf = {g: [] for g in groups}
    grec, gbas = {g: 0 for g in groups}, {g: 0 for g in groups}

    def ship(g, recs):
        bs = batches_for(recs, qs)
        for q in qs:
            b = bs[q]
            inqs[q].put((g, b.data, b.n_reads, b.n_bases))

    last = time.time()
    for line in stream:
        f, mq, s, ql = line.rstrip(b"\n").split(b"\t")
        if s == b"*":
            n["no_seq"] += 1
            continue
        fl = int(f)
        m = int(mq)
        n["records"] += 1
        n["bases"] += len(s)
        if fl & 0x4:
            n["unmapped"] += 1
        if fl & 0x200:
            n["qcfail"] += 1
        if ql == b"*":
            ql = None
            n["no_quality"] += 1
        if m == 255:
            n["mapq255"] += 1
        hi = MAPQ_SPLIT <= m < 255
        n["mapq_ge20"] += hi
        if default:
            g = ("D" if fl & 0x400 else "N") + ("_hi" if hi else "_lo")
        elif fl & 0x4:
            g = ("D" if fl & 0x400 else "N") + ("_unmapped_m20+" if hi else "_unmapped")
        else:
            g = ("D_" if fl & 0x400 else "N_") + table[m]
        n["duplicates"] += bool(fl & 0x400)
        grec[g] += 1
        gbas[g] += len(s)
        buf[g].append((s, ql))
        if len(buf[g]) >= BATCH_READS:
            ship(g, buf[g])
            buf[g] = []
        if a.max_records and n["records"] >= a.max_records:
            break
        if time.time() - last > 300:
            last = time.time()
            log(f"  {n['records']:,} records ({n['records'] / (last - t0):,.0f}/s), {n['duplicates']:,} dup, {n['unmapped']:,} unmapped")
    for g in groups:
        if buf[g]:
            ship(g, buf[g])
    t_stream = time.time() - t0
    for q in qs:
        inqs[q].put(None)
    res = {}
    for _ in qs:
        r = outq.get()
        res[r[0]] = r
    for p in procs.values():
        p.join()
    errs = {q: r[2] for q, r in res.items() if r[2]}
    if errs:
        sys.exit(f"worker errors: {errs}")
    for q in qs:
        for g, (c, line) in res[q][1].items():
            save_array(os.path.join(a.out, f"counts_{g}_q{q}.npy"), c)
            meta[f"report_{g}_q{q}"] = line
    if not default:
        meta.update(group_records=grec, group_bases=gbas)
    meta.update(n, seconds_stream=round(t_stream, 1), seconds_total=round(time.time() - t0, 1),
                finished=time.strftime("%Y-%m-%d %H:%M:%S"), max_records=a.max_records, complete=not a.max_records)
    tmp = os.path.join(a.out, "RUN_META.json.tmp")
    with open(tmp, "w") as fh:
        json.dump(meta, fh, indent=1)
    os.replace(tmp, os.path.join(a.out, "RUN_META.json"))
    log(json.dumps({k: meta[k] for k in ("records", "duplicates", "unmapped", "mapq_ge20", "bases", "seconds_stream", "seconds_total")}))


if __name__ == "__main__":
    main()
