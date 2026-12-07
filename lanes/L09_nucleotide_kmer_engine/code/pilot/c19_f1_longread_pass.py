"""C19: F1 long-read check with Mac-free words. GATED design (lane WL70, 2026-12-07). NOT RUN: it needs a new read pass.

Why a read pass: no k = 31 count of the panel words in the F1 HiFi / ONT reads exists locally (the U1d tables hold 101,063
candidate 31-mers of other families; the miR-430 HiFi table is k = 21 {definition}; no whole-read k = 31 database).

  python -B c19_f1_longread_pass.py plan              inputs, sizes, memory, the steps (reads nothing but file sizes)
  python -B c19_f1_longread_pass.py prepare           reference side only (no reads): Mac-free word filter per word class from
                                                      the stored marker tables -> out\\C19\\C19_MAC_FREE_WORDS_per_class.tsv
  python -B c19_f1_longread_pass.py count --tech hifi --go [--restart]
                                                      the read pass; a second call RESUMES from the checkpoint (Windows Python, engine count_reads on the FASTQ stream; no
                                                      WSL). REFUSED unless --go is given AND the file C19_AUTHOR_GO.txt exists
                                                      in the lane folder (written by the coordinator after the author's go).
  python -B c19_f1_longread_pass.py estimate --tech hifi
                                                      dosage of the Mac-free Gar words of each family against Mac-free
                                                      single-copy control words, beside the assembled Gar count

Design
  reads      F1 (CG_F) HiFi  E:\\01-catfish_assembly\\00-READS\\hifi\\CG_F_HIFI_None_reads.fastq.gz   (14.2 GB gz)
             F1 (CG_F) ONT   E:\\01-catfish_assembly\\00-READS\\nanopore\\CG_F_nanopore_None_reads.fastq.gz (15.4 GB gz)
  words      the cohort union (1,541,182 31-mers, hash b2210ef8...), counted whole; the Mac-free filter is applied AFTER
             counting, so the same store also gives the unfiltered columns
  Mac-free   family word: ref_count@Mac = 0 on v1.0.2 (marker_candidates.tsv); control word: Gar count 1 and Mac count 0
             (needs the per-haplotype reference counts of the W25 control words: step `prepare-controls`, one reference
             pass through a COPY of the reference cache, no reads; not written yet - see the note in `plan`)
  expected   the F1 carries ONE C. gariepinus haplotype: a Mac-free Gar word of multiplicity q is expected q times the
             depth of a Mac-free single-copy Gar control word; estimate = n_units x sum(N) / sum(q x D(gc)); reported
             against the assembled Gar count (pass rule of C19: 'reported against the assembled count')
  controls   NEG- words not found in the reference (engine set name NEG-absent_words; share seen), control split in 5 parts (ratio within the gate's tolerance), both in the
             same pass; POS-: the composite spike of C14 on the F1 counts
  limits     ONT error rate lowers every 31-mer count (target and control alike: the ratio is kept, the depth is not);
             minQ masking is not applied to long reads (Q0 only); one sample: nothing here is a population value
  resume     counts_<tech>.npy + STATE_<tech>.json are rewritten every 2,000,000 reads (counts first, then the state with the md5
             of the counts). A second `count` call skips the reads already counted and goes on; it refuses when the two files
             do not agree (a stop between the two writes), when the word list changed, or when the skipped reads do not hold
             the recorded number of bases (another file). `--restart` discards the checkpoint on purpose.
  cost       HiFi about 30 Gb, ONT about 25-30 Gb; the cohort decode counted 10.8 Gb in 18 min under WSL with 2 workers;
             this route is single-process Windows Python: estimated 1.5-3 h per technology (<= 4 h rule: one technology
             per step, checkpoint per 2,000,000 reads), memory about 0.3 GB (one KmerIndex)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(HERE))

LANE = r"D:\_WL_KWeave_engine_gate_C11_C19_2026-12-07"
OUT = os.path.join(LANE, "out", "C19")
GO_FILE = os.path.join(LANE, "C19_AUTHOR_GO.txt")
PANELS = r"D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\cohort_run_v102_2026-12-01\panels"
READS = {"hifi": r"E:\01-catfish_assembly\00-READS\hifi\CG_F_HIFI_None_reads.fastq.gz",
         "ont": r"E:\01-catfish_assembly\00-READS\nanopore\CG_F_nanopore_None_reads.fastq.gz"}
FAMILIES = ["TRIM16_like_LG02_LG08", "C_type_lectin", "hatching_enzyme_2_like", "aerolysin_like", "histone_H2B_like", "TAAR", "CaSR_like"]
K = 31
MIN_FREE_MB = 1500
CHECKPOINT_READS = 2_000_000


def refuse_unless_go(go, go_file=GO_FILE):
    """The read pass starts only with --go AND the author's go recorded in the lane folder. Returns None, or exits with
    code 1 and a REFUSED message on stderr (sys.exit with a string)."""
    if not go:
        sys.exit("REFUSED: the F1 long-read pass reads 14-15 GB of FASTQ; pass --go (and the author's go must be recorded in "
                 + go_file + ")")
    if not os.path.exists(go_file):
        sys.exit(f"REFUSED: {go_file} not found: the author has not approved this read pass")


def cmd_plan():
    import psutil
    print(__doc__)
    for t, p in READS.items():
        print(f"{t}: {p}: {'%.1f GB' % (os.path.getsize(p) / 1e9) if os.path.exists(p) else 'not found'}")
    print(f"memory available now: {psutil.virtual_memory().available / 1e6:.0f} MB (the count step asks >= {MIN_FREE_MB})")
    print(f"author go file: {GO_FILE}: {'present' if os.path.exists(GO_FILE) else 'not present'}")


def mac_free_table(panels=PANELS, families=FAMILIES):
    """Per family word class: words of the panel, and how many are Mac-free (ref_count@Mac = 0). Reference side only."""
    import pandas as pd
    rows = []
    for fid in families:
        m = pd.read_csv(os.path.join(panels, fid, "marker_candidates.tsv"), sep="\t",
                        usecols=["status", "ref_in_target@Gar", "off_target@Gar", "ref_count@Mac", "ref_in_target@Mac"])
        acc = m.status == "ACCEPT"
        gar = acc & (m["ref_in_target@Gar"] > 0) & (m["off_target@Gar"] == 0)
        rows.append(dict(word_class=f"{fid}|Gar_words", n_words=int(gar.sum()), n_mac_free=int((gar & (m["ref_count@Mac"] == 0)).sum()),
                         share_mac_free=round(float((gar & (m["ref_count@Mac"] == 0)).sum() / max(int(gar.sum()), 1)), 4),
                         usable_in_F1_check="yes" if (gar & (m["ref_count@Mac"] == 0)).any() else "no"))
        mac = acc & (m["ref_in_target@Gar"] == 0) & (m["ref_in_target@Mac"] > 0)
        rows.append(dict(word_class=f"{fid}|Mac_only_words", n_words=int(mac.sum()), n_mac_free=0, share_mac_free=0.0,
                         usable_in_F1_check="no (Mac-only words are not Mac-free; in the F1 they report the Mac haplotype)"))
    return pd.DataFrame(rows)


def cmd_prepare():
    os.makedirs(OUT, exist_ok=True)
    t = mac_free_table()
    t.to_csv(os.path.join(OUT, "C19_MAC_FREE_WORDS_per_class.tsv"), sep="\t", index=False, lineterminator="\n")
    print(t.to_string(index=False))


class CheckpointError(RuntimeError):
    pass


def _md5_array(a):
    import hashlib
    import numpy as np
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def load_checkpoint(out_dir, tech, words_hash, n_words):
    """(counts, reads, bases) of a checkpoint, or None when there is none. Refuses (CheckpointError) a checkpoint whose
    two files do not agree or that belongs to another word list."""
    import numpy as np
    pc, ps = os.path.join(out_dir, f"counts_{tech}.npy"), os.path.join(out_dir, f"STATE_{tech}.json")
    if not os.path.exists(pc) and not os.path.exists(ps):
        return None
    if not (os.path.exists(pc) and os.path.exists(ps)):
        raise CheckpointError(f"{out_dir}: only one of counts_{tech}.npy / STATE_{tech}.json exists: not a checkpoint (use --restart)")
    st = json.load(open(ps))
    c = np.load(pc)
    if st.get("words_hash") != words_hash or c.size != n_words:
        raise CheckpointError("the checkpoint was counted on another word list (use another folder or --restart)")
    if st.get("counts_md5") != _md5_array(c):
        raise CheckpointError("counts file and state file do not agree (stopped between the two writes): refused; use --restart")
    return c.astype(np.int64), int(st["reads"]), int(st["bases"])


def count_stream(words, source, out_dir, tech, checkpoint_reads=CHECKPOINT_READS, max_reads=0, log=print, resume=True):
    """Count `words` (uint64, sorted, unique) in the read stream with engine functions only (core.KmerIndex,
    core.count_read_stream). Every `checkpoint_reads` reads, and at the end, counts_<tech>.npy and then STATE_<tech>.json
    (reads, bases, md5 of the counts, hash of the word list) are rewritten: a stopped pass loses at most one block.
    resume=True: an existing checkpoint is loaded, the first STATE.reads reads of the stream are skipped (their bases must
    add up to STATE.bases, else CheckpointError: not the same stream) and counting goes on. resume=False starts from zero.
    max_reads: stop after that many reads of the stream in total (a checkpoint is written). Returns (counts, state)."""
    import numpy as np
    from nkmer import core
    os.makedirs(out_dir, exist_ok=True)
    if not np.array_equal(np.unique(words), words):
        raise ValueError("the word list must be sorted and unique (counts are aligned to it)")
    wh = core.kmer_set_hash(words, K)
    idx = core.KmerIndex(words)
    total = np.zeros(words.size, np.int64)
    n_reads = n_bases = block_bp = skip = skip_bases_expected = 0
    ck = load_checkpoint(out_dir, tech, wh, words.size) if resume else None
    if ck is not None:
        total, skip, skip_bases_expected = ck
        log(f"{tech}: resume from the checkpoint: {skip:,} reads ({skip_bases_expected / 1e9:.2f} Gb) are skipped")
    block = []
    skipped_bases = 0

    def flush():
        nonlocal total, block, block_bp
        if block:
            total += core.count_read_stream(block, K, idx)[0]
            block, block_bp = [], 0
        tmp = os.path.join(out_dir, f"counts_{tech}.tmp.npy")
        np.save(tmp, total)
        os.replace(tmp, os.path.join(out_dir, f"counts_{tech}.npy"))
        tmp = os.path.join(out_dir, f"STATE_{tech}.tmp.json")
        json.dump(dict(tech=tech, reads=n_reads, bases=n_bases, counts_md5=_md5_array(total), words_hash=wh, n_words=int(words.size),
                       time=time.strftime("%Y-%m-%d %H:%M:%S")), open(tmp, "w"))
        os.replace(tmp, os.path.join(out_dir, f"STATE_{tech}.json"))
    for seq in source:
        if n_reads < skip:
            n_reads += 1
            skipped_bases += len(seq)
            if n_reads == skip:
                if skipped_bases != skip_bases_expected:
                    raise CheckpointError(f"the first {skip:,} reads hold {skipped_bases:,} bases, the checkpoint recorded "
                                          f"{skip_bases_expected:,}: not the same read stream; nothing counted")
                n_bases = skipped_bases
            continue
        block.append(seq)
        n_reads += 1
        n_bases += len(seq)
        block_bp += len(seq)
        if block_bp >= 50_000_000:          # 50 Mb of reads in memory at most
            total += core.count_read_stream(block, K, idx)[0]
            block, block_bp = [], 0
        if n_reads % checkpoint_reads == 0:
            flush()
            log(f"{tech}: {n_reads:,} reads, {n_bases / 1e9:.2f} Gb")
        if max_reads and n_reads >= max_reads:
            break
    if n_reads < skip:
        raise CheckpointError(f"the stream ended after {n_reads:,} reads, the checkpoint recorded {skip:,}: not the same read stream")
    flush()
    return total, dict(reads=n_reads, bases=n_bases, resumed_from_reads=skip)


def cmd_count(tech, go, max_reads=0, restart=False):
    refuse_unless_go(go)
    import numpy as np
    import psutil
    from nkmer.readers import FastxSource
    if psutil.virtual_memory().available / 1e6 < MIN_FREE_MB:
        sys.exit(f"STOP: under {MIN_FREE_MB} MB available; nothing started")
    words = np.load(os.path.join(PANELS, "UNION_words.npy"))
    src = FastxSource(READS[tech], sample="F1_CG_F_" + tech, read_source="full")
    if restart:
        for f in (f"counts_{tech}.npy", f"STATE_{tech}.json", f"RUN_META_{tech}.json"):
            if os.path.exists(os.path.join(OUT, f)):
                os.replace(os.path.join(OUT, f), os.path.join(OUT, f + time.strftime(".discarded_%Y%m%d_%H%M%S")))
    total, st = count_stream(words, src, OUT, tech, max_reads=max_reads, resume=not restart,
                             log=lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True))
    json.dump(dict(st, tech=tech, source_id=src.source_id, n_words=int(words.size), complete=not max_reads,
                   finished=time.strftime("%Y-%m-%d %H:%M:%S")), open(os.path.join(OUT, f"RUN_META_{tech}.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "prepare", "count", "estimate"])
    ap.add_argument("--tech", default="hifi", choices=list(READS))
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--max-reads", type=int, default=0)
    ap.add_argument("--restart", action="store_true", help="count: set the existing checkpoint aside (renamed, not deleted) and start from zero")
    a = ap.parse_args()
    if a.cmd == "plan":
        cmd_plan()
    elif a.cmd == "prepare":
        cmd_prepare()
    elif a.cmd == "count":
        cmd_count(a.tech, a.go, a.max_reads, a.restart)
    else:
        sys.exit("estimate: not written before the count exists (it needs the Mac-free control words: per-haplotype reference "
                 "counts of the W25 control words, a reference pass through a copy of the reference cache). Design in the docstring.")


if __name__ == "__main__":
    main()
