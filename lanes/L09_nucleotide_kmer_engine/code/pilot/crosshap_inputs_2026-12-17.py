"""Build the input tables of the cross-haplotype word table (KWeave stage 1b, 17 Dec 2026) from the sources the Cluster
Cards real r3 run audited (its AUDIT_inputs.tsv) and the CopyWeave r3 anchor tables. Reads only; writes the tables and an
md5 inventory to --out. No id is matched across haplotypes; copies are keyed by the copy_id of the issuing table.

  python -B pilot/crosshap_inputs_2026-12-17.py --out <run folder>/inputs [--plan]

Sources (paths are data locations of this project; md5 of each is written to INPUTS_md5.tsv):
  cards_members   Cluster Cards real r3 CLUSTER_MEMBERS.tsv (586 catalogue clusters; 0-based half-open)
  hogweave_*      HOGweave run of record tables named in the cards AUDIT_inputs.tsv (family-unit clusters, 1-based closed,
                  converted; partner_clusters = the catalogue pairs; family_id = catalogue label)
  panel_*         KWeave / CopyWeave panel (WL99): gene_copies.tsv (model transcript) and cds.tsv (0-based half-open)
  anchors_*       CopyWeave r3 ANCHORS_USED.tsv of E1 (TRIM) and E2 (NLR), placed anchors only (0-based half-open)
  gff_*           LiftOn protein-coding GFF3 the anchors were placed on (CDS of the anchor genes, found by exact gene
                  coordinates; the mRNA with the longest CDS is used, ties: first in the file)
"""
import argparse
import hashlib
import json
import os
import sys

import pandas as pd

L = "E:/_WL126_weave_toolkit_development_2026-12-12"
HW = "D:/_WL_GFC_SD_closure_2026-11-29_data/L93_2026-12-02/HOGweave_out/RECORD_L14_T1_17taxa_gfc071_2026-12-01/tables"
SRC = {
    "cards_members": f"{L}/runs/cluster_cards/real_r3_2026-12-12/CLUSTER_MEMBERS.tsv",
    "cards_audit_inputs": f"{L}/runs/cluster_cards/real_r3_2026-12-12/AUDIT_inputs.tsv",
    "hogweave_clusters": f"{HW}/clusters.tsv",
    "hogweave_cluster_members": f"{HW}/cluster_members.tsv",
    "hogweave_copies": f"{HW}/copies.tsv",
    "panel_gene_copies": "E:/_WL99_work/panel/gene_copies.tsv",
    "panel_cds": "E:/_WL99_work/panel/cds.tsv",
    "anchors_E1_TRIM16like_r3": f"{L}/runs/copyweave_E1_TRIM16like_r3/ANCHORS_USED.tsv",
    "anchors_E2_NLR_r3": f"{L}/runs/copyweave_E2_NLR_r3/ANCHORS_USED.tsv",
    "gff_Gar": "F:/data/fClaHyb_func_annotation_v1.0/fClaHyb_Gar/fClaHyb_Gar_genes_lifton/biotype_subsets/fClaHyb_Gar.lifton.protein_coding.gff3",
    "gff_Mac": "F:/data/fClaHyb_func_annotation_v1.0/fClaHyb_Mac/fClaHyb_Mac_genes_lifton/biotype_subsets/fClaHyb_Mac.lifton.protein_coding.gff3",
    "reference": "D:/fClaHyb_v1.0.2_2026-11-29/fClaHyb_v1.0.2_GarMac_LG.fa",
    "reference_fai": "D:/fClaHyb_v1.0.2_2026-11-29/fClaHyb_v1.0.2_GarMac_LG.fa.fai",
    "reference_sha256sums": "D:/fClaHyb_v1.0.2_2026-11-29/SHA256SUMS.txt",
}
PREFIX = {"Gar": "C_gar_", "Mac": "C_mac_"}


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def read(path):
    return pd.read_csv(path, sep="\t", comment="#", dtype=str, keep_default_na=False)


def hap_of_contig(c):
    for h, p in PREFIX.items():
        if c.startswith(p):
            return h
    return ""


def anchor_cds(anchors, gff, hap):
    """CDS segments (0-based half-open) of the GFF gene whose exact coordinates equal each anchor end on this haplotype."""
    want = {(r.contig, int(r.start0) + 1, int(r.end)): r.copy_id for r in anchors.itertuples() if r.haplotype == hap}
    genes, mrna, cds = {}, {}, {}
    with open(gff, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 9:
                continue
            attrs = dict(x.split("=", 1) for x in p[8].split(";") if "=" in x)
            if p[2] == "gene" and (p[0], int(p[3]), int(p[4])) in want:
                genes[attrs.get("ID", "")] = want[(p[0], int(p[3]), int(p[4]))]
            elif p[2] in ("mRNA", "transcript") and attrs.get("Parent", "") in genes:
                mrna[attrs.get("ID", "")] = genes[attrs["Parent"]]
            elif p[2] == "CDS":
                for par in attrs.get("Parent", "").split(","):
                    if par in mrna:
                        cds.setdefault(par, []).append((p[0], int(p[3]) - 1, int(p[4])))
    rows = []
    best = {}
    for m, segs in cds.items():
        c = mrna[m]
        bp = sum(e - s for _c, s, e in segs)
        if c not in best or bp > best[c][1]:
            best[c] = (m, bp)
    for c, (m, _bp) in best.items():
        for contig, s, e in sorted(set(cds[m]), key=lambda x: x[1]):
            rows.append(dict(copy_id=c, contig=contig, start0=s, end=e, transcript_id=m, source=f"gff_{hap} (exact gene coordinates; longest CDS)"))
    return rows, len(want), len(best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args()
    if a.plan:
        for k, v in SRC.items():
            print(k, v, os.path.exists(v), os.path.getsize(v) if os.path.exists(v) else "")
        return
    os.makedirs(a.out, exist_ok=True)
    inv = [dict(role=k, path=v, bytes=os.path.getsize(v), md5=md5(v)) for k, v in SRC.items()]
    pd.DataFrame(inv).to_csv(os.path.join(a.out, "INPUTS_md5.tsv"), sep="\t", index=False, lineterminator="\n")
    # ---- clusters and members
    cm = read(SRC["cards_members"])
    cm["cluster_set"] = "catalogue clusters (Cluster Cards real r3, 586)"
    hc = read(SRC["hogweave_clusters"])
    fu = set(hc.loc[hc.cluster_set.str.startswith("clusters of the family unit"), "cluster_id"])
    hm = read(SRC["hogweave_cluster_members"])
    hm = hm[hm.cluster_id.isin(fu)].copy()
    hcp = read(SRC["hogweave_copies"]).set_index("copy_id")
    hm["haplotype"] = hcp.loc[hm.copy_id, "haplotype"].to_numpy()
    hm["contig"] = hcp.loc[hm.copy_id, "chromosome"].to_numpy()
    hm["start0"] = (hm.member_start.astype(int) - 1).astype(str)        # 1-based closed -> 0-based half-open
    hm["end"] = hm.member_end
    hm["strand"] = hcp.loc[hm.copy_id, "strand"].to_numpy()
    hm["has_gene_model"] = hcp.loc[hm.copy_id, "has_gene_model"].to_numpy()
    hm["cluster_set"] = "family-unit clusters (HOGweave view inclusive_gap500kb_min3)"
    cols = ["cluster_id", "copy_id", "haplotype", "contig", "start0", "end", "strand", "has_gene_model", "cluster_set"]
    mem = pd.concat([cm[cols], hm[cols]], ignore_index=True)
    clusters = mem[["cluster_id", "haplotype", "copy_id", "cluster_set"]].drop_duplicates()
    # copies: one row per copy_id; coordinate disagreements between sources are listed, the cards row is kept
    first = mem.drop_duplicates("copy_id")
    conflicts = mem.merge(first[["copy_id", "contig", "start0", "end"]], on="copy_id", suffixes=("", "_kept"))
    conflicts = conflicts[(conflicts.contig != conflicts.contig_kept) | (conflicts.start0 != conflicts.start0_kept) | (conflicts.end != conflicts.end_kept)]
    copies = first[["copy_id", "haplotype", "contig", "start0", "end", "strand", "has_gene_model"]].copy()
    copies["role"] = "cluster_member"
    copies["clusters"] = copies.copy_id.map(clusters.groupby("copy_id").cluster_id.agg(lambda x: ";".join(sorted(set(x)))))
    copies["source"] = copies.copy_id.map(mem.drop_duplicates("copy_id").set_index("copy_id").cluster_set)
    # ---- anchors (placed ends only)
    an_rows, pair_rows = [], []
    for role in ("anchors_E1_TRIM16like_r3", "anchors_E2_NLR_r3"):
        t = read(SRC[role])
        t = t[t.placed == "yes"]
        for r in t.itertuples():
            ids = {}
            for side in ("a", "b"):
                contig = getattr(r, f"{side}_contig")
                hap = hap_of_contig(contig)
                cid = getattr(r, f"copy_{side}").replace("copy:", "", 1)
                ids[hap] = cid
                an_rows.append(dict(copy_id=cid, haplotype=hap, contig=contig, start0=getattr(r, f"{side}_start0"), end=getattr(r, f"{side}_end"),
                                    strand=getattr(r, f"{side}_strand"), has_gene_model="yes", role="anchor", clusters="", source=role))
            pair_rows.append(dict(pair_id=f"{role.split('_')[1]}:{r.anchor_pair}", run=role, scope="flank" if r.side in ("left", "right") else "inside",
                                  copy_gar=ids.get("Gar", ""), copy_mac=ids.get("Mac", "")))
    an = pd.DataFrame(an_rows).drop_duplicates()
    same = an.merge(copies[["copy_id", "contig", "start0", "end"]], on=["copy_id"], how="inner", suffixes=("", "_m"))
    clash = same[(same.contig != same.contig_m) | (same.start0 != same.start0_m) | (same.end != same.end_m)]
    if len(clash):
        raise SystemExit(f"anchor copy ids equal to member copy ids with other coordinates: {clash.copy_id.tolist()}")
    copies.loc[copies.copy_id.isin(an.copy_id), "role"] = "cluster_member;anchor"
    copies = pd.concat([copies, an[~an.copy_id.isin(copies.copy_id)].drop_duplicates("copy_id")], ignore_index=True)
    copies["native_id"] = copies.copy_id.str.split(":", n=1).str[1]
    # ---- CDS segments: panel model transcript; anchors from the GFF by exact gene coordinates
    gc = read(SRC["panel_gene_copies"])[["copy_id", "model_transcript", "has_model"]]
    cds = read(SRC["panel_cds"])
    model = gc.set_index("copy_id").model_transcript
    cds = cds[cds.copy_id.isin(copies.copy_id)]
    cds = cds[cds.transcript_id == cds.copy_id.map(model)]
    cds = cds.assign(source="panel cds.tsv (model transcript of gene_copies.tsv)")
    seg_rows = cds[["copy_id", "contig", "start0", "end", "transcript_id", "source"]].to_dict("records")
    need = copies[(copies.role.str.contains("anchor")) & (~copies.copy_id.isin(cds.copy_id))]
    gff_note = {}
    for hap in ("Gar", "Mac"):
        rows, n_want, n_found = anchor_cds(need, SRC[f"gff_{hap}"], hap)
        seg_rows += rows
        gff_note[hap] = dict(anchor_ends=n_want, with_cds=n_found)
    segs = pd.DataFrame(seg_rows)
    # ---- catalogue pairs (partner_clusters of HOGweave, Gar rows) and labels
    pairs = []
    for r in hc[hc.haplotype == "Gar"].itertuples():
        for p in [x.strip() for x in str(r.partner_clusters).replace(",", ";").split(";")]:
            if p and p != "none":
                pairs.append(dict(cluster_a=r.cluster_id, cluster_b=p, cluster_set=r.cluster_set))
    cat = pd.DataFrame(pairs).drop_duplicates()
    labels = hc[["cluster_id", "family_id", "cluster_set"]].rename(columns={"family_id": "catalogue_label"})
    # ---- write
    copies = copies[["copy_id", "haplotype", "native_id", "contig", "start0", "end", "strand", "has_gene_model", "role", "clusters", "source"]]
    for name, df in (("copies", copies), ("cds_segments", segs), ("clusters", clusters), ("catalogue_pairs", cat), ("cluster_labels", labels),
                     ("anchor_pairs", pd.DataFrame(pair_rows)), ("coordinate_conflicts", conflicts)):
        df.to_csv(os.path.join(a.out, f"{name}.tsv"), sep="\t", index=False, lineterminator="\n")
    note = dict(n_copies=len(copies), by_hap=copies.haplotype.value_counts().to_dict(), n_clusters=clusters.cluster_id.nunique(),
                n_catalogue_pairs=len(cat), catalogue_pairs_by_set=cat.cluster_set.value_counts().to_dict(),
                n_copies_with_cds=int(segs.copy_id.nunique()), n_anchor_pairs=len(pair_rows), anchor_cds=gff_note,
                n_coordinate_conflicts=len(conflicts), membership="label-seeded [METHOD NOT YET CORRECT]")
    with open(os.path.join(a.out, "INPUTS_note.json"), "w") as fh:
        json.dump(note, fh, indent=1)
    print(json.dumps(note, indent=1))


if __name__ == "__main__":
    sys.exit(main())
