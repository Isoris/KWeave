"""Region lists for the region-first read source, and the table that says where region mode is NOT valid (F-C07b).

regions_from_panel   target intervals (+ pad), the intervals of the control set, optionally every reference
                     occurrence of a panel word (+ pad), merged and sorted. This list is what `samtools view -M -L`
                     reads; the depth estimator uses the same list by construction (its windows lie inside it).
read_source_table    per target: 'regions' is allowed only when the target is PLACED in the reference the reads were
                     aligned to. A target without interval, a target on a contig that is not in the CRAM's reference
                     (e.g. Mac copies read from Gar-frame CRAMs), or a target flagged as collapsed / multi-array
                     gets 'full decode required' with the reason.
expected_slice       arithmetic of the slice: records, text bytes, gzip bytes, CRAM containers touched and seconds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import core


def merge_regions(intervals, pad=0, contig_lengths=None, contig_order=None):
    """[(contig, start0, end, ...)] -> merged, sorted [(contig, start0, end)] with `pad` added on both sides
    (clipped to the contig). Order = contig_order (e.g. the .fai order, which is what samtools expects) or name."""
    per = {}
    for c, s, e, *_ in intervals:
        s, e = max(0, int(s) - pad), int(e) + pad
        if contig_lengths is not None:
            if c not in contig_lengths:
                raise KeyError(f"region contig {c} is not in the reference")
            e = min(e, int(contig_lengths[c]))
        if e > s:
            per.setdefault(str(c), []).append((s, e))
    order = [c for c in (contig_order or sorted(per)) if c in per]
    out = []
    for c in order:
        cur = None
        for s, e in sorted(per[c]):
            if cur is not None and s <= cur[2]:
                cur[2] = max(cur[2], e)
            else:
                cur = [c, s, e]
                out.append(cur)
    return [tuple(x) for x in out]


def regions_from_panel(target_intervals=(), control_intervals=(), word_hits=None, k=31, pad=1000, word_pad=500,
                       reference=None):
    """Region list of a panel. target_intervals / control_intervals: [(contig, start0, end, ...)];
    word_hits: optional (contig names list, hit_contig idx array, hit_pos array) = every reference occurrence of a
    panel word (from the reference count cache), each padded by word_pad. pad applies to targets and controls.
    reference (path) gives contig lengths and the .fai order."""
    lengths = order = None
    if reference is not None:
        fai = core.read_fai(str(reference))
        if fai is None:
            raise FileNotFoundError(f"no .fai next to {reference}")
        lengths, order = {c: v[0] for c, v in fai.items()}, list(fai)
    iv = [(c, max(0, int(s) - pad), int(e) + pad) for c, s, e, *_ in list(target_intervals) + list(control_intervals)]
    if word_hits is not None:
        names, hc, hp = word_hits
        hc, hp = np.asarray(hc), np.asarray(hp)
        for ci in np.unique(hc):
            p = np.sort(hp[hc == ci])
            if not p.size:
                continue
            brk = np.flatnonzero(np.r_[True, p[1:] - p[:-1] > 2 * word_pad + k])
            ends = np.r_[p[brk[1:] - 1], p[-1]]
            for s, e in zip(p[brk], ends):
                iv.append((names[int(ci)], max(0, int(s) - word_pad), int(e) + k + word_pad))
    return merge_regions(iv, 0, lengths, order)


def select_records(records, regions, include_unmapped=False):
    """What `samtools view -M -L regions.bed [+ '*']` returns, in pure Python: every record whose aligned reference
    span overlaps a region, once; with include_unmapped also the unplaced records (reference '*'). A placed record
    without CIGAR (an unmapped mate placed at its mate's position) is tested at its position. Used to slice a BAM
    natively and to emulate region mode in the tests."""
    from .bamio import ref_length
    per = {}
    for c, s, e in regions:
        per.setdefault(c, ([], []))
        per[c][0].append(s)
        per[c][1].append(e)
    per = {c: (np.array(a, np.int64), np.array(b, np.int64)) for c, (a, b) in per.items()}
    for r in records:
        if r[1] == "*" or r[2] < 0:
            if include_unmapped:
                yield r
            continue
        if r[1] not in per:
            continue
        starts, ends = per[r[1]]
        s = r[2]
        e = s + max(1, ref_length(r[4]))
        i = np.searchsorted(ends, s, side="right")
        if i < starts.size and starts[i] < e:
            yield r


def words_inside_regions(n_words, hit_word, hit_contig, hit_pos, contig_names, regions, k=31):
    """bool per word: the word has at least one reference occurrence and EVERY occurrence [pos, pos + k) lies inside a
    region. hit_word / hit_contig / hit_pos = the hit arrays of cache.reference_counts (index of the word, index of
    the contig, 0-based position); contig_names = its contig list. A read that carries an occurrence inside a region
    overlaps the region, so `samtools view -L` returns it; a word with an occurrence outside the slice can be read
    from reads that were never extracted."""
    hit_word, hit_contig, hit_pos = np.asarray(hit_word), np.asarray(hit_contig), np.asarray(hit_pos)
    inside_hit = np.zeros(hit_word.size, bool)
    per = {}
    for c, s, e in regions:
        per.setdefault(c, ([], []))
        per[c][0].append(s)
        per[c][1].append(e)
    for ci, name in enumerate(contig_names):
        if name not in per:
            continue
        st, en = np.array(per[name][0], np.int64), np.array(per[name][1], np.int64)
        sel = np.flatnonzero(hit_contig == ci)
        i = np.searchsorted(st, hit_pos[sel], side="right") - 1
        inside_hit[sel] = (i >= 0) & (en[np.maximum(i, 0)] >= hit_pos[sel] + k)
    n_hit = np.bincount(hit_word, minlength=n_words)
    n_in = np.bincount(hit_word[inside_hit], minlength=n_words)
    return (n_hit > 0) & (n_in == n_hit)


def censor_outside_slice(counts, inside):
    """Counts from a region slice -> float array where every word that is not wholly inside the slice is NaN
    (CENSORED: missing, never zero). An earlier lane counted flank words at +-250 kb from slices cut at +-100 kb and
    read 0 for four families (request R13). Returns (censored counts, number of words censored)."""
    c = np.asarray(counts, float).copy()
    inside = np.asarray(inside, bool)
    c[~inside] = np.nan
    return c, int((~inside).sum())


def regions_bp(regions):
    return int(sum(e - s for _c, s, e in regions))


def read_source_table(targets, cram_contigs, collapsed=(), note_by_target=None):
    """Which read source each target may use.

    targets       iterable of nkmer.Target (or objects with target_id, contig, has_interval, target_class)
    cram_contigs  contig names of the reference the reads were aligned to (the CRAM header / its .fai)
    collapsed     target ids (or target classes) known to be collapsed in the reference or to attract reads of
                  other arrays (satellite families): reads carrying their words may be placed elsewhere."""
    cram_contigs, collapsed = set(cram_contigs), set(collapsed)
    rows = []
    for t in targets:
        if not t.has_interval:
            rs, why = "full decode required", "the target has no interval on the reference (sequence-only target): its reads have no known placement"
        elif t.contig not in cram_contigs:
            rs, why = "full decode required", (f"contig {t.contig} is not in the reference the reads were aligned to "
                                               "(for example Mac copies read from Gar-frame CRAMs): reads are placed elsewhere or unmapped")
        elif t.target_id in collapsed or t.target_class in collapsed:
            rs, why = "full decode required", "declared collapsed / multi-array: reads carrying its words pile on other loci"
        else:
            rs, why = "regions+unmapped allowed after parity", ("placed in the alignment reference; region mode replaces full decode only "
                                                                "when the parity test passes for this target (PROPOSAL criterion)")
        rows.append(dict(target_id=t.target_id, target_class=t.target_class, contig=t.contig if t.has_interval else "",
                         read_source=rs, reason=(note_by_target or {}).get(t.target_id, why)))
    return pd.DataFrame(rows)


def expected_slice(regions, mean_depth, read_length, n_unmapped=0, genome_bp=None, file_bytes=None, total_records=None,
                   records_per_container=10_000, text_bytes_per_record=None, gzip_ratio=0.30,
                   read_mb_per_s=3.4, decode_records_per_s=275_000):
    """Arithmetic (not a measurement) for one fish: records in the regions = bp x depth / read length; text bytes =
    records x (2 x read length + 60); gzip about 30 % of the text (PROPOSAL figure for quality strings; measure on
    the first fish). Containers touched = every region touches at least one CRAM container (10,000 records by
    default); seconds = bytes of those containers / read rate of /mnt/d under WSL + records / decode rate (both
    figures measured by the three-fish pilot for sequential reads; random access was not measured)."""
    bp = regions_bp(regions)
    recs = int(bp * mean_depth / read_length) + int(n_unmapped)
    tb = text_bytes_per_record or (2 * read_length + 60)
    out = dict(n_regions=len(regions), regions_bp=bp, records=recs, text_bytes=recs * tb,
               gzip_bytes=int(recs * tb * gzip_ratio))
    if genome_bp and file_bytes and total_records:
        n_cont = total_records / records_per_container
        bp_per_cont = genome_bp / n_cont
        touched = 0
        for _c, s, e in regions:
            touched += int((e - s) / bp_per_cont) + 1
        touched = min(n_cont, touched) + (n_unmapped / records_per_container)
        byt = touched * file_bytes / n_cont
        out.update(containers_total=int(n_cont), containers_touched=int(touched), bytes_read=int(byt),
                   seconds_read=round(byt / (read_mb_per_s * 1e6), 1),
                   seconds_decode=round(touched * records_per_container / decode_records_per_s, 1))
        out["seconds_total"] = round(out["seconds_read"] + out["seconds_decode"], 1)
    return out
