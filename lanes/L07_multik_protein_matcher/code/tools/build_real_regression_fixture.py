"""Build the small frozen REAL regression fixture (run once, 2026-11-29; rerun only to rebuild it).

The only script of this lane that reads project data, and it reads them read-only:
  pairs table of record  F:/data/Siluriformes_comparative_v1.0/_orthogroup_pairs_divergence_2026-10-29/pairs_1to1_divergence_17sp.tsv
  proteomes              .../_panel_annotations_2026-10/orthofinder_inputs_v5_noX/Clarias_gariepinus.faa, Clarias_macrocephalus.faa
It keeps 12 of the 17,614 one-to-one pairs (24 proteins): both proteins <= 500 residues, pairs sorted by
(stored jaccard4, Orthogroup), 12 evenly spaced positions, so the stored values span their range.
Outputs (in code/fixture): real_1to1_regression.faa, real_1to1_regression_pairs.tsv (stored jaccard4 copied as text).
Purpose: the regression test "legacy_j4_distinct_set reproduces the stored values of record". No analysis.
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from aamultik.pipeline import read_fasta      # noqa: E402

B = "F:/data/Siluriformes_comparative_v1.0/"
PAIRS = B + "_orthogroup_pairs_divergence_2026-10-29/pairs_1to1_divergence_17sp.tsv"
INP = B + "_panel_annotations_2026-10/orthofinder_inputs_v5_noX/"
OUT = os.path.join(os.path.dirname(HERE), "fixture")
N = 12

if __name__ == "__main__":
    with open(PAIRS, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    total = len(rows)
    rows = [r for r in rows if int(r["len_gar"]) <= 500 and int(r["len_mac"]) <= 500]
    rows.sort(key=lambda r: (float(r["jaccard4"]), r["Orthogroup"]))
    pick = [rows[round(i * (len(rows) - 1) / (N - 1))] for i in range(N)]
    seqs = {}
    for sp in ("Clarias_gariepinus", "Clarias_macrocephalus"):
        seqs.update(read_fasta(INP + sp + ".faa"))
    with open(os.path.join(OUT, "real_1to1_regression.faa"), "w", encoding="utf-8", newline="\n") as fh:
        for r in pick:
            for i in (r["gar_id"], r["mac_id"]):
                fh.write(">%s\n%s\n" % (i, seqs[i]))
    with open(os.path.join(OUT, "real_1to1_regression_pairs.tsv"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("pair_id\tseq_a\tseq_b\tlen_a\tlen_b\tstored_jaccard4\tsource\n")
        for r in pick:
            fh.write("%s\t%s\t%s\t%s\t%s\t%s\t%s\n" % (r["Orthogroup"], r["gar_id"], r["mac_id"], r["len_gar"], r["len_mac"],
                                                    r["jaccard4"], "pairs_1to1_divergence_17sp.tsv column jaccard4"))
    print("pairs in the table of record:", total, "| eligible (both <= 500 aa):", len(rows), "| kept:", len(pick))
