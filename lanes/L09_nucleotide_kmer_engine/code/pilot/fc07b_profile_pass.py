"""Round F-C07b: where does the time of a counting pass go, and what does bait extraction cost? (author question, 30 Nov:
"why not k-mer extract reads first and only then count?"). Synthetic record stream only (no WSL, no real read):
reads of 134 bp (the cohort read length) with qualities, as 8-field SAM text; a panel of 397,225 random words (the size of the W25
panel + controls); 4 % of the reads carry one panel word (the share the three-fish pilot implies: about 3 M of 75 M records).

  python fc07b_profile_pass.py [n_records]      default 200,000 records
Prints records per second of each stage on this machine at this moment (other jobs share the CPU: figures are a lower bound).
"""
import gzip
import os
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

import nkmer  # noqa: E402
from nkmer import core, bamio, stream  # noqa: E402
from nkmer.readers import ReadPolicy  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000
L, K, NW = 134, 31, 397_225
TMP = os.environ.get("TMP", r"D:\_tmp_kmer_engine_F-C07b")
rng = np.random.default_rng(1)
ACGT = np.frombuffer(b"ACGT", np.uint8)
words = np.unique(core.canonical_int(rng.integers(0, 2 ** 62, NW + 5000, dtype=np.uint64), K))[:NW]
wstr = core.decode_kmers(words[:8000], K)
reads = ACGT[rng.integers(0, 4, (N, L))]
carry = np.flatnonzero(rng.random(N) < 0.04)
for i in carry:
    reads[i, 40:40 + K] = np.frombuffer(wstr[i % wstr.size].encode(), np.uint8)
qual = np.full((N, L), 40 + 33, np.uint8)
qual[rng.random((N, L)) < 0.03] = 10 + 33
dup = rng.random(N) < 0.026
lines = [b"r%d\t%d\tC_gar_LG01\t%d\t60\t134M\t" % (i, 1024 if dup[i] else 0, 1000 + i) + reads[i].tobytes() + b"\t" + qual[i].tobytes() + b"\n" for i in range(N)]
rows = []


def stage(name, fn, n=N, note=""):
    t0 = time.perf_counter()
    out = fn()
    dt = time.perf_counter() - t0
    rows.append((name, n, dt, n / dt, note))
    print(f"{name:<62s} {n:>9,d} records  {dt:7.2f} s  {n / dt:>10,.0f} records/s  {note}", flush=True)
    return out


recs = stage("1 parse SAM text -> records (bamio.read_sam_text)", lambda: list(bamio.read_sam_text(lines)))
joined = stage("2 join a batch, no quality mask (Q0)", lambda: [stream.join_masked(b, 0) for b in stream.batches(recs, 5000)])
masked = stage("3 join a batch + mask bases below Q20", lambda: [stream.join_masked(b, 20) for b in stream.batches(recs, 5000)])
index = core.KmerIndex(words)
enc = stage("4 encode bases to 2-bit codes", lambda: [core.encode(j) for j in joined])
km = stage("5 canonical 31-mers of every window (both strands)", lambda: [core.canonical_kmers(c, K) for c in enc])
stage("6 look the windows up in the 397,225-word table", lambda: [index.lookup(k_[0]) for k_ in km])
stage("5f forward-strand 31-mers only (bait test)", lambda: [core.forward_kmers(c, K) for c in enc])
bait = nkmer.BaitSet(words, K)
stage("7 bait membership per read (forward words, both-orientation table)", lambda: [bait.hit_mask([r[5] for r in b]) for b in stream.batches(recs, 5000)])
pol1 = [ReadPolicy(0, 0x900, True)]
pol8 = [ReadPolicy(q, 0x900, True, "both", req) for q in (0, 20, 25, 30) for req in (0, 0x400)] + [ReadPolicy(q, 0x900, False) for q in (0, 20, 25, 30)]
src = lambda: stream.ListSource(recs, "profile", "full", 0x900)  # noqa: E731
empty = lambda: stream.ListSource([], "empty", "full", 0x900)  # noqa: E731
t0 = time.perf_counter()
nkmer.scan_records(empty(), K, words, pol1, threads=1)
fix1 = time.perf_counter() - t0
t0 = time.perf_counter()
nkmer.scan_records(empty(), K, words, pol8, threads=1)
fix8 = time.perf_counter() - t0
print(f"fixed cost of a call (index of the 397,225 words, result tables): 1 policy {fix1:.2f} s, 12 policies {fix8:.2f} s (not per record)")
c1 = stage("8 count, 1 policy (scan_records, 1 thread)", lambda: nkmer.scan_records(src(), K, words, pol1, threads=1))
c8 = stage("9 count, 4 Q x (all / non-dup / dup-only) = 12 policies, 1 thread", lambda: nkmer.scan_records(src(), K, words, pol8, threads=1))
c8t = stage("9t same, 4 threads (one per Q)", lambda: nkmer.scan_records(src(), K, words, pol8, threads=4))
store = os.path.join(TMP, f"profile_bait_{os.getpid()}.sam.gz")
man = stage("10 bait-extract pass (membership + write kept records, gzip 1)", lambda: nkmer.bait_extract(src(), bait, store))
ss = nkmer.StoreSource(store)
kept = man["records_kept"]
c8s = stage("11 count 12 policies FROM THE BAIT STORE (read gzip + parse + count)", lambda: nkmer.scan_records(ss, K, words, pol8, threads=1), n=kept,
            note=f"store: {kept:,} records kept of {N:,}, {man['bytes'] / kept:.0f} bytes/record")
same = all((c8s["counts"][p] == c8["counts"][p]).all() for p in pol8) and all((c8t["counts"][p] == c8["counts"][p]).all() for p in pol8)
print("counts from the bait store equal to direct counting for every word and every policy:", same)
print(f"reads kept by the bait test: {kept / N:.4f} of the records; store bytes per kept record {man['bytes'] / kept:.0f}")
os.remove(store)
os.remove(store + ".manifest.json")
r = {n: (dt, rate) for n, _n, dt, rate, _note in rows}
per = {k_: v[0] / N for k_, v in r.items()}
per["8 count, 1 policy (scan_records, 1 thread)"] = (r["8 count, 1 policy (scan_records, 1 thread)"][0] - fix1) / N
for k9 in ("9 count, 4 Q x (all / non-dup / dup-only) = 12 policies, 1 thread", "9t same, 4 threads (one per Q)"):
    per[k9] = (r[k9][0] - fix8) / N
store_per_kept = (r["11 count 12 policies FROM THE BAIT STORE (read gzip + parse + count)"][0] - fix8) / kept
F = 75_000_000
print(f"\nprojection to one fish of {F:,} primary records (seconds = records x seconds per record measured above; single process):")
print(f"  decode by samtools (pilot, measured there): {F / 275_000:,.0f} s")
for label, key in (("parse text", "1 parse SAM text -> records (bamio.read_sam_text)"), ("count 1 policy", "8 count, 1 policy (scan_records, 1 thread)"),
                   ("count 12 policies, 1 thread", "9 count, 4 Q x (all / non-dup / dup-only) = 12 policies, 1 thread"),
                   ("count 12 policies, 4 threads", "9t same, 4 threads (one per Q)"),
                   ("bait-extract pass", "10 bait-extract pass (membership + write kept records, gzip 1)")):
    print(f"  {label:<32s} {per[key] * F:>8,.0f} s = {per[key] * F / 60:6.1f} min")
print(f"  count 12 policies from the bait store ({kept / N:.3f} of the records = {F * kept / N:,.0f} records; {store_per_kept * 1e6:.0f} microseconds per kept record "
      f"+ {fix8:.0f} s fixed): {store_per_kept * F * kept / N + fix8:,.0f} s")
