"""Shared fixture of the MAPQ interval tests (test_fc07e_mapq_bins.py, test_fc07e_mapq_driver.py): a 30-kb random genome,
a union word list with two 'families' and two control sets, a fake record stream ('FLAG<tab>MAPQ<tab>SEQ<tab>QUAL' lines),
an independent counter, and a runner of the glue script's own main(). No real reads. Not collected by unittest (no test*)."""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import time
import types

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PILOT = os.path.join(CODE, "pilot")
for _p in (CODE, PILOT, os.path.join(CODE, "tests", "data")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from nkmer import core  # noqa: E402
import fc07c_stream_count as G  # noqa: E402
import fc07c_stream_count_before_MAPQ_bins_20261201 as G_OLD  # noqa: E402  (the script before the change, frozen)
import fc07e_mapq_bins as E  # noqa: E402

K = 31
NEW, OLD = G, G_OLD
EDGES = "1,10,20,30,60"
CLASSES = ["m0", "m1-9", "m10-19", "m20-29", "m30-59", "m60+", "m255", "unmapped", "unmapped_m20+"]
LO = ["m0", "m1-9", "m10-19", "m255", "unmapped"]
HI = ["m20-29", "m30-59", "m60+", "unmapped_m20+"]
_COMP = bytes.maketrans(b"ACGT", b"TGCA")
W = {}


def rc(s):
    return s.translate(_COMP)[::-1]


def expected_class(fl, m):
    """Written independently of the script: the class of the docstring of fc07c_stream_count.py."""
    if fl & 0x4:
        return "unmapped_m20+" if 20 <= m <= 254 else "unmapped"
    if m == 255:
        return "m255"
    for lab, lo, hi in (("m0", 0, 0), ("m1-9", 1, 9), ("m10-19", 10, 19), ("m20-29", 20, 29), ("m30-59", 30, 59), ("m60+", 60, 254)):
        if lo <= m <= hi:
            return lab
    raise AssertionError(m)


def run_script(mod, stream, out, extra=(), words=None):
    """The script's own main() (argument parsing included) on a fake stdin; its worker processes are real (spawn).
    In-process only to save one interpreter start per run on the shared machine. Returns an object with returncode and
    stderr (the exit message)."""
    argv = ["--stdin", "--fish", "FIXFISH", "--words", words or W["words"], "--out", out, "--source-id", "fixture|fake stream"] + list(extra)
    keep = sys.stdin, sys.argv
    sys.stdin, sys.argv = types.SimpleNamespace(buffer=io.BytesIO(stream)), [mod.__file__] + argv
    r = types.SimpleNamespace(returncode=0, stderr=b"", stdout=b"")
    t0 = time.time()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            mod.main()
    except SystemExit as e:
        r.returncode = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        r.stderr = str(e.code).encode()
    finally:
        sys.stdin, sys.argv = keep
    W.setdefault("seconds", []).append((os.path.basename(mod.__file__), " ".join(extra), round(time.time() - t0, 1)))
    return r


def lines(records):
    return b"".join(b"%d\t%d\t%s\t%s\n" % (fl, m, s, q) for fl, m, s, q, _p in records)


def oracle(records, q):
    """Independent count: {(dup letter, class): int64 array over the union words}; bases with quality < q are 'N'."""
    out = {}
    index = W["index"]
    for fl, m, s, ql, _p in records:
        if s == b"*":
            continue
        if q and ql != b"*":
            s = bytes(78 if (c - 33) < q else b for b, c in zip(s, ql))
        key = ("D" if fl & 0x400 else "N", expected_class(fl, m))
        a = out.setdefault(key, np.zeros(W["ks"].size, np.int64))
        for i in range(len(s) - K + 1):
            w = s[i:i + K]
            j = index.get(w)
            if j is None:
                j = index.get(rc(w))
            if j is not None:
                a[j] += 1
    return out


def build(runs):
    """World + the script runs asked: runs = [(name, module, extra arguments)]."""
    tmp = tempfile.mkdtemp(prefix="nkmer_mapq_", dir=os.environ.get("TMP"))
    W.clear()
    W["tmp"] = tmp
    rng = np.random.default_rng(20261201)
    genome = bytes(np.frombuffer(b"ACGT", np.uint8)[rng.integers(0, 4, 30000)])
    W["genome"] = genome
    # union words: every 31-mer of the first 26 kb (controls 0-20 kb, family FA 20-22 kb, family FB 22-24 kb) + absent words
    wins = [genome[i:i + K] for i in range(0, 26000 - K + 1)]
    canon = [min(w, rc(w)) for w in wins]
    absent = [bytes(np.frombuffer(b"ACGT", np.uint8)[rng.integers(0, 4, K)]) for _ in range(200)]
    canon_abs = [min(w, rc(w)) for w in absent]
    ints = core.kmers_from_strings([c.decode() for c in canon + canon_abs], K)
    ks = np.unique(ints)
    idx = np.searchsorted(ks, ints)
    W["ks"] = ks
    W["index"] = {c: int(i) for c, i in zip(canon + canon_abs, idx)}
    W["words"] = os.path.join(tmp, "UNION_words.npy")
    np.save(W["words"], ks)
    pos = np.arange(len(wins))
    role = np.where(pos < 20000 - K, "control", np.where(pos < 24000 - K, "family_panel", "other"))
    fam = np.where((pos >= 20000) & (pos < 22000 - K), "FA", np.where((pos >= 22000) & (pos < 24000 - K), "FB", ""))
    role = np.where((role == "family_panel") & (fam == ""), "other", role)
    cls = np.where(role == "control", "CTRL_genome_unique", np.where(role == "family_panel", np.char.add(fam.astype(str), "|Gar_words"), "other"))
    R = pd.DataFrame(dict(kmer_int=ints[:len(wins)], union_index=idx[:len(wins)], word_class=cls, family=fam, role=role, multiplicity=1,
                          gc_count=[sum(c in b"GC" for c in w) for w in wins], pos0=pos, n_units=1, unit="copy", group=""))
    busco = R[(R.role == "control") & (R.pos0 % 2 == 0)].assign(word_class="CTRL_BUSCO_subset")
    neg = pd.DataFrame(dict(kmer_int=ints[len(wins):], union_index=idx[len(wins):], word_class="NEG-absent_words", family="", role="NEG",
                            multiplicity=1, gc_count=0, pos0=0, n_units=1, unit="", group=""))
    W["roles"] = pd.concat([R[R.role != "other"], busco, neg], ignore_index=True)
    # records: (flag, MAPQ, SEQ, QUAL, position)
    mapqs = np.array([0, 0, 0, 1, 5, 9, 10, 15, 19, 20, 25, 29, 30, 45, 59, 60, 60, 60, 60, 254])
    recs = []
    for i in range(5000):
        p = int(rng.integers(0, 30000 - 100))
        s = genome[p:p + 100]
        fl = 0
        if rng.random() < 0.5:
            s, fl = rc(s), 16
        if rng.random() < 0.08:
            fl |= 0x400
        m = int(mapqs[rng.integers(0, mapqs.size)])
        if rng.random() < 0.05:
            fl |= 0x4
            m = 0
        if rng.random() < 0.01:
            m = 255
        if rng.random() < 0.01:
            fl |= 0x200
        # base qualities: 40, with 3 % of the bases between 5 and 19 (so that the threshold 20 masks some words, not all)
        qv = np.where(rng.random(100) < 0.03, rng.integers(5, 20, 100), 40)
        ql = bytes((33 + qv).astype(np.uint8))
        if i % 97 == 0:
            ql = b"*"
        if i % 211 == 0:
            s = s[:40] + b"N" + s[41:]
        recs.append((fl, m, s, ql, p))
    for j, (fl, m) in enumerate([(0x4, 37), (0x4 | 0x400, 20), (0x4, 255), (0x4, 19), (0x4 | 0x400, 254)] * 3):   # unmapped with a MAPQ field
        p = 20100 + 37 * j
        recs.append((fl, m, genome[p:p + 100], b"I" * 100, p))
    for j, (fl, m) in enumerate([(0x400, 255), (0x400 | 16, 255), (0x400, 254), (0x400, 1), (0x400, 10)] * 2):    # rare duplicate classes
        p = 5000 + 53 * j
        recs.append((fl, m, genome[p:p + 100], b"I" * 100, p))
    recs.insert(7, (0, 60, b"*", b"*", 0))
    W["recs"] = recs
    W["stream"] = lines(recs)
    W["runs"] = {}
    for name, script, extra in runs:
        out = os.path.join(tmp, name, "fish", "FIXFISH")
        r = run_script(script, W["stream"], out, extra)
        assert r.returncode == 0, (name, r.stderr[-1500:])
        with open(os.path.join(out, "DRIVER_OK.json"), "w") as fh:
            json.dump(dict(wsl_exit=0, seconds=1.0), fh)
        W["runs"][name] = out
    return W


def destroy():
    print("seconds per script run:", W.get("seconds"), file=sys.stderr)
    shutil.rmtree(W.get("tmp", ""), ignore_errors=True)


def meta(name):
    return E.read_meta(W["runs"][name])


def arr(name, group, q):
    return np.load(os.path.join(W["runs"][name], f"counts_{group}_q{q}.npy"))
