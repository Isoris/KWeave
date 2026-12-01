"""Part 2 glue (fix round F-C07c, 2026-12-01), adapted from lane L16 stream_count.py: ONE full decode of one fish's CRAM,
run INSIDE WSL, records read from stdin as 'FLAG<tab>MAPQ<tab>SEQ<tab>QUAL' lines (Windows Python feeds the CRAM bytes to
`samtools view -F 0x900 -T <v1.0 Gar FASTA> - | cut -f2,5,10,11`, see fc07c_cohort_gfc.py count).

Every primary record (mapped and unmapped; secondary 0x100 + supplementary 0x800 dropped by samtools, as W25 / L16) is
put in ONE of four groups:  N = not duplicate, D = duplicate (flag 0x400)  x  lo = MAPQ < 20, hi = MAPQ >= 20
(MAPQ 255 'not available' goes to lo; unmapped records have MAPQ 0 -> lo). For each base-quality threshold q (default
0 and 20; the engine's own masking readers.mask_low_quality) one worker PROCESS counts the union word list in the four
group streams with the engine's public count_reads() (no cache: the checkpoint is the per-fish folder, written at the
end with RUN_META.json complete = true). Policies are sums of groups (exact: counts are sums over reads):
  duplicates excluded = N_lo + N_hi ; included = + D_lo + D_hi ; MAPQ >= 20 only = the *_hi groups.

  python3 fc07c_stream_count.py --stdin --fish CGA315 --words /mnt/d/.../UNION_words.npy --out /mnt/d/.../fish/CGA315
"""
from __future__ import annotations

import argparse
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
from nkmer.readers import ReadPolicy, mask_low_quality  # noqa: E402
from nkmer.settings import Settings  # noqa: E402

K = 31
BATCH_READS = 5000
GROUPS = ("N_lo", "N_hi", "D_lo", "D_hi")
MAPQ_SPLIT = 20


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _worker(q, ks, src, inq, outq):
    try:
        sub = {g: queue.Queue(maxsize=8) for g in GROUPS}
        res, ended = {}, {g: False for g in GROUPS}

        def it(g):
            while True:
                b = sub[g].get()
                if b is None:
                    ended[g] = True
                    return
                yield core.ReadBatch(*b)

        def run(g):
            try:
                res[g] = nkmer.count_reads(ks, K, lambda: it(g), cache_dir=None, source_id=f"{src}|group={g}",
                                           settings=Settings(threads=1), policy=ReadPolicy(q, 0x900, True, "both"),
                                           read_source="full", log=log)
            except Exception as e:  # noqa: BLE001
                res[g] = e
            finally:
                while not ended[g]:
                    if sub[g].get() is None:
                        ended[g] = True

        th = {g: threading.Thread(target=run, args=(g,), daemon=True) for g in GROUPS}
        for t in th.values():
            t.start()
        while True:
            item = inq.get()
            if item is None:
                break
            sub[item[0]].put(item[1:])
        for g in GROUPS:
            sub[g].put(None)
        for t in th.values():
            t.join()
        errs = {g: repr(r) for g, r in res.items() if isinstance(r, Exception)}
        if errs:
            outq.put((q, None, repr(errs)))
            return
        outq.put((q, {g: (res[g][0].astype(np.int32), res[g][1].line()) for g in GROUPS}, None))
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fish", required=True)
    ap.add_argument("--words", required=True, help="uint64 .npy of canonical 31-mers (sorted unique)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--qs", default="0,20")
    ap.add_argument("--source-id", required=True)
    ap.add_argument("--stdin", action="store_true")
    ap.add_argument("--max-records", type=int, default=0)
    a = ap.parse_args()
    qs = [int(x) for x in a.qs.split(",")]
    ks = np.load(a.words).astype(np.uint64)
    if not (np.unique(ks).size == ks.size and (np.diff(ks.astype(np.uint64)) > 0).all()):
        sys.exit("word list must be sorted unique canonical integers")
    os.makedirs(a.out, exist_ok=True)
    meta = dict(fish=a.fish, n_words=int(ks.size), words=a.words, words_hash=core.kmer_set_hash(ks, K), source_id=a.source_id,
                qs=qs, groups=list(GROUPS), mapq_split=MAPQ_SPLIT, started=time.strftime("%Y-%m-%d %H:%M:%S"),
                python=f"{platform.system()} {sys.version.split()[0]} numpy {np.__version__}", read_source="full",
                policy_text="samtools view -F 0x900 (primary records, mapped + unmapped); QC-fail 0x200 records counted; "
                            "groups by duplicate flag and MAPQ < / >= 20 (255 -> lo)")
    ctx = mp.get_context("fork" if LINUX else "spawn")
    outq = ctx.Queue()
    inqs = {q: ctx.Queue(maxsize=8) for q in qs}
    procs = {q: ctx.Process(target=_worker, args=(q, ks, a.source_id, inqs[q], outq), daemon=True) for q in qs}
    for p in procs.values():
        p.start()
    log("start", a.fish, "words", ks.size, "qs", qs)
    t0 = time.time()
    stream = sys.stdin.buffer
    n = dict(records=0, bases=0, duplicates=0, unmapped=0, qcfail=0, no_quality=0, mapq_ge20=0, mapq255=0, no_seq=0)
    buf = {g: [] for g in GROUPS}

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
        g = ("D" if fl & 0x400 else "N") + ("_hi" if hi else "_lo")
        n["duplicates"] += bool(fl & 0x400)
        buf[g].append((s, ql))
        if len(buf[g]) >= BATCH_READS:
            ship(g, buf[g])
            buf[g] = []
        if a.max_records and n["records"] >= a.max_records:
            break
        if time.time() - last > 300:
            last = time.time()
            log(f"  {n['records']:,} records ({n['records'] / (last - t0):,.0f}/s), {n['duplicates']:,} dup, {n['unmapped']:,} unmapped")
    for g in GROUPS:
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
            np.save(os.path.join(a.out, f"counts_{g}_q{q}.npy"), c)
            meta[f"report_{g}_q{q}"] = line
    meta.update(n, seconds_stream=round(t_stream, 1), seconds_total=round(time.time() - t0, 1),
                finished=time.strftime("%Y-%m-%d %H:%M:%S"), max_records=a.max_records, complete=not a.max_records)
    tmp = os.path.join(a.out, "RUN_META.json.tmp")
    with open(tmp, "w") as fh:
        json.dump(meta, fh, indent=1)
    os.replace(tmp, os.path.join(a.out, "RUN_META.json"))
    log(json.dumps({k: meta[k] for k in ("records", "duplicates", "unmapped", "mapq_ge20", "bases", "seconds_stream", "seconds_total")}))


if __name__ == "__main__":
    main()
