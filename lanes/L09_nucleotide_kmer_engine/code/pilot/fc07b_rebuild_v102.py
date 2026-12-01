"""Round F-C07b, work item G: reference-side rebuild of the miR-430 panel (+ the control windows) on fClaHyb v1.0.2.
Bounded real step, reference side only (no read). v1.0.2 = v1.0.1 with two LG15 intervals replaced by N.

  python fc07b_rebuild_v102.py measure     time the scan of ONE contig with the union of the words; print the projection; stop
  python fc07b_rebuild_v102.py run         one reference pass on v1.0.2 (new cache store: every word is screened again), then
                                           discover per set and the comparison of word states against the v1.0.1 panel
Target tables: the tables of the 2026-11-29 pilot (coordinates; carried only because both .fai agree on names and lengths).
Threads: 2 (a first attempt of another lane with 8 threads ran out of memory).
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import nkmer  # noqa: E402
from nkmer import core  # noqa: E402
from nkmer.cache import reference_counts  # noqa: E402

OLD_REF = r"D:\fClaHyb_v1.0.1_2026-11-29\fClaHyb_v1.0.1_GarMac_LG.fa"
NEW_REF = r"D:\fClaHyb_v1.0.2_2026-11-29\fClaHyb_v1.0.2_GarMac_LG.fa"
NEW_SHA = "38af451986484af928a2e85324e20c4b593330fcb138d913f3023cea8c9d8dd4"          # D:\fClaHyb_v1.0.2_2026-11-29\SHA256SUMS.txt
MASK = r"D:\fClaHyb_v1.0.2_2026-11-29\MASK_INTERVALS_v1.0.2.bed"
PILOT = r"D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\pilot_5S_miR430_2026-11-29"
TDIR, OLD = os.path.join(PILOT, "targets"), os.path.join(PILOT, "reference_side")
CACHE = r"D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\cache"
OUT = r"D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\F-C07b_2026-11-30\rebuild_v1.0.2"
SETS = ["MIR430_S0_array", "MIR430_S1_hairpins", "MIR430_S2_junctions", "MIR430_S3_units", "CONTROLS_S9"]
HAP = {"Gar": "C_gar_", "Mac": "C_mac_"}
K = 31
S = nkmer.Settings(threads=2)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_sets():
    sets, allk = {}, []
    for n in SETS:
        sets[n] = nkmer.TargetSet.from_tsv(os.path.join(TDIR, n + ".tsv"), reference=NEW_REF)
        ks = [core.kmers_of(t.sequence, K)[0] for t in sets[n] if t.target_type != "context"]
        allk.append(np.unique(np.concatenate(ks)))
        n_masked = sum(1 for t in sets[n] if t.target_type != "context" and set(t.sequence.upper()) <= {"N"})
        log(f"{n}: {len(sets[n]):,} rows, {allk[-1].size:,} distinct {K}-mers on v1.0.2; targets that are all N now: {n_masked}")
    return sets, np.unique(np.concatenate(allk))


def main(mode):
    assert nkmer.same_coordinates(OLD_REF, NEW_REF), "v1.0.1 and v1.0.2 differ in contig names or lengths"
    os.makedirs(OUT, exist_ok=True)
    sets, union = load_sets()
    log(f"union: {union.size:,} words")
    fai = core.read_fai(NEW_REF)
    if mode == "measure":
        name = "C_gar_LG15"
        t0 = time.time()
        seq = core.fetch(NEW_REF, fai, name, 0, fai[name][0])
        res = core.scan_sequences([(name, seq)], K, core.KmerIndex(union), True, S.scan_chunk_bp, None, 2)
        dt = time.time() - t0
        total = sum(v[0] for v in fai.values())
        log(f"{name}: {len(seq):,} bp scanned in {dt:.1f} s with 2 threads = {len(seq) / dt / 1e6:.2f} Mb/s; N bases {seq.upper().count(b'N'):,}; "
            f"hits {res.hit_idx.size:,}")
        log(f"projection for the whole reference ({total:,} bp): {total / (len(seq) / dt) / 60:.1f} min for the one scan pass")
        return
    t0 = time.time()
    sha = core.sha256_file(NEW_REF, memo_dir=CACHE)
    assert sha == NEW_SHA, f"reference on disk {sha} is not the v1.0.2 file of SHA256SUMS.txt"
    log(f"sha256 of v1.0.2 verified ({time.time() - t0:.0f} s)")
    timing = [("sha256 of the reference", time.time() - t0)]
    t0 = time.time()
    _k, _c, _h, _ct, rep = reference_counts(union, K, NEW_REF, CACHE, "F-C07b_rebuild_v1.0.2_union", log=None, threads=2)
    timing.append((f"ONE reference pass on v1.0.2 ({rep.n_counted:,} words counted, {rep.n_from_cache:,} from cache)", time.time() - t0))
    log(rep.line(), f"({time.time() - t0:.0f} s)")
    del _k, _c, _h
    rows, changed = [], []
    for n in SETS:
        t0 = time.time()
        cat, comp = nkmer.rebuild(os.path.join(TDIR, n + ".tsv"), NEW_REF, old_reference=OLD_REF, old_panel_dir=os.path.join(OLD, n),
                                  mask_bed=MASK, out_dir=os.path.join(OUT, n), k=K, cache_dir=CACHE, settings=S, haplotypes=HAP,
                                  background="own", approved_reference_sha256=NEW_SHA, near_match=False)
        timing.append((f"discover + compare {n}", time.time() - t0))
        c = comp["counts"]
        c.insert(0, "set", n)
        rows.append(c)
        ch = comp["changed"]
        ch.insert(0, "set", n)
        changed.append(ch)
        log(f"{n}: panel version {cat.panel_version}; words changed {len(ch):,} ({time.time() - t0:.0f} s)")
        del cat
    C = pd.concat(rows, ignore_index=True)
    C.to_csv(os.path.join(OUT, "REBUILD_v1.0.2_states_old_vs_new_all_sets.tsv"), sep="\t", index=False, lineterminator="\n")
    CH = pd.concat(changed, ignore_index=True)
    CH.to_csv(os.path.join(OUT, "REBUILD_v1.0.2_words_changed_all_sets.tsv"), sep="\t", index=False, lineterminator="\n")
    T = pd.DataFrame(timing, columns=["step", "seconds"]).round(1)
    T.to_csv(os.path.join(OUT, "TIMING_rebuild_v1.0.2.tsv"), sep="\t", index=False, lineterminator="\n")
    pd.set_option("display.width", 200)
    print(C.to_string(index=False))
    print(CH.groupby(["set", "status_old", "status_new"]).size().to_string())
    print(T.to_string(index=False))
    json.dump(dict(new_reference=NEW_REF, sha256=sha, old_reference=OLD_REF, mask=MASK, sets=SETS, out=OUT), open(os.path.join(OUT, "REBUILD_manifest.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "measure")
