"""Six-frame candidates: a protein query against a DNA window.

This is the only place where strand matters: the DNA window is translated in the three frames of each strand,
so a reverse-strand copy is found without any reverse-complement canonical form of protein k-mers.

Two kinds of rows per query and window
  segment rows     stop-to-stop segments of the translation (>= sixframe_min_aa residues), each compared with the
                   query like any protein pair. A copy broken by a frameshift or an internal stop appears as
                   two or more segments, each holding only part of the query.
  ALL_FRAMES row   the pooled exact k-mer profile of all six frames. Only the direction query -> window is
                   meaningful there (C_k = share of the query's k-mer windows found anywhere in the window);
                   Jaccard is not reported for it. A broken copy keeps a high ALL_FRAMES containment while its
                   best single segment drops: that difference is the broken-ORF signal.

Relation to the existing search (not replaced, not edited): h08_genome_check.py / w38_common.py use exact 4-mers
with a diagonal rule (>= 3 hits on one diagonal) and report covered protein positions. The containment here has
no diagonal rule, so it is not the same number and must not be put in the same column.

Protein-pair calibration does not transfer to six-frame candidates (spec 08 v1.1): these rows carry raw measures
only, and a candidate found by this route alone stays a single-route candidate. No value here establishes
orthology or presence / absence.
"""
import numpy as np

from .settings import SETTINGS
from .profiles import build_profile, compare_profiles, merge_kprofiles, pair_measures_k, clean_sequence

_BASES = "TCAG"
_AAS = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"   # standard code, codon order TCAG^3
CODON = {a + b + c: _AAS[16 * i + 4 * j + k] for i, a in enumerate(_BASES) for j, b in enumerate(_BASES)
         for k, c in enumerate(_BASES)}
_COMP = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")


def reverse_complement(dna):
    return dna.translate(_COMP)[::-1]


def translate(dna):
    """standard code; '*' = stop; 'X' = codon with any character other than A C G T"""
    dna = dna.upper()
    return "".join(CODON.get(dna[i:i + 3], "X") for i in range(0, len(dna) - len(dna) % 3, 3))


def six_frames(dna):
    """[(strand '+' / '-', frame 0..2, translation)]; frame f starts at base f of that strand"""
    dna = "".join(dna.split()).upper()
    rc = reverse_complement(dna)
    return [(st, f, translate(s[f:])) for st, s in (("+", dna), ("-", rc)) for f in range(3)]


def stop_to_stop_segments(dna, min_aa=None):
    """stop-free segments of the six translations. start0 / end0 = 0-based half-open coordinates on the
    FORWARD strand of the window, whatever the strand of the segment."""
    min_aa = SETTINGS["sixframe_min_aa"] if min_aa is None else min_aa
    dna = "".join(dna.split()).upper()
    L = len(dna)
    out = []
    for strand, f, aa in six_frames(dna):
        i = 0
        for part in aa.split("*"):
            j = i + len(part)
            if len(part) >= min_aa:
                s0, e0 = f + 3 * i, f + 3 * j
                if strand == "-":
                    s0, e0 = L - e0, L - s0
                out.append(dict(seg_id="%s%d:%d-%d" % (strand, f + 1, s0, e0), strand=strand, frame=f + 1,
                                start0=s0, end0=e0, aa=part))
            i = j + 1
    return out


def score_query_vs_window(query_id, query_seq, window_id, dna, settings=None):
    """rows (list of dict) for one query protein against one DNA window: the listed segments, best first by
    the k = 4 containment of the query in the segment, then the ALL_FRAMES row."""
    s = settings or SETTINGS
    ks = s["ks"]
    qp = build_profile(query_id, query_seq, s)
    dna = "".join(dna.split()).upper()
    rows = []
    for seg in stop_to_stop_segments(dna, s["sixframe_min_aa"]):
        sp = build_profile(seg["seg_id"], seg["aa"], s, clean=False)
        pr = compare_profiles(qp, sp, s)
        d = dict(query_id=query_id, window_id=window_id, row_type="segment", seg_id=seg["seg_id"], strand=seg["strand"],
                 frame=seg["frame"], start0=seg["start0"], end0=seg["end0"], query_len=qp.length, seg_len_aa=sp.length,
                 flags=";".join(pr.flags) if pr.flags else "none")
        for k in ks:
            d["containment_query_in_target_k%d" % k] = pr.get("containment_a_in_b", k)
            d["containment_target_in_query_k%d" % k] = pr.get("containment_b_in_a", k)
            d["jaccard_multiset_k%d" % k] = pr.get("jaccard_multiset", k)
            d["jaccard_set_k%d" % k] = pr.get("jaccard_set", k)
        rows.append(d)
    kref = 4 if 4 in ks else ks[0]
    col = "containment_query_in_target_k%d" % kref

    def key(d):
        v = d[col]
        return (-(v if np.isfinite(v) else -1.0), d["seg_id"])

    rows.sort(key=key)
    rows = [r for r in rows if np.isfinite(r[col]) and r[col] > 0][:s["sixframe_report_top"]]
    for i, r in enumerate(rows):
        r["rank"] = i + 1
        r["margin_to_next"] = r[col] - rows[i + 1][col] if i + 1 < len(rows) else float("nan")
    frames = [build_profile("f", aa, s, clean=False) for _, _, aa in six_frames(dna)]
    allrow = dict(query_id=query_id, window_id=window_id, row_type="ALL_FRAMES", seg_id="ALL_FRAMES", strand=".", frame=0,
                  start0=0, end0=len(dna), query_len=qp.length, seg_len_aa=sum(f.length for f in frames),
                  flags="pooled_six_frames;jaccard_not_applicable", rank=0, margin_to_next=float("nan"))
    for k in ks:
        m = pair_measures_k(qp.by_k[k], merge_kprofiles([f.by_k[k] for f in frames]), s)
        allrow["containment_query_in_target_k%d" % k] = m["containment_a_in_b"]
        allrow["containment_target_in_query_k%d" % k] = float("nan")
        allrow["jaccard_multiset_k%d" % k] = float("nan")
        allrow["jaccard_set_k%d" % k] = float("nan")
    best = rows[0][col] if rows else 0.0
    allv = allrow[col]
    allrow["best_segment_containment_k%d" % kref] = best
    allrow["all_frames_minus_best_segment_k%d" % kref] = allv - best if np.isfinite(allv) else float("nan")
    for r in rows:
        r["best_segment_containment_k%d" % kref] = best
        r["all_frames_minus_best_segment_k%d" % kref] = allrow["all_frames_minus_best_segment_k%d" % kref]
    return rows + [allrow]


def back_translate(protein, rng):
    """fixture helper: a coding sequence for the protein, synonymous codon drawn with the portable generator"""
    by_aa = {}
    for cod in sorted(CODON):
        by_aa.setdefault(CODON[cod], []).append(cod)
    return "".join(rng.choice(by_aa[a]) for a in clean_sequence(protein))
