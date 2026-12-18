"""Depth-based dosage next to word-based dosage (port of lane WL04 / W35 05_k6_depth_dosage.py, 27 Nov 2026, and the
structural-variant lookup of 09_sv_het_check, 28 Nov 2026).

Per individual and mapping-quality setting (every declared setting side by side, never one chosen silently):
    D_bg                     median depth of the background intervals (single-copy proxy genes of the user's assembly)
    cluster dosage, gene sum sum over the measured copies of a cluster of (copy depth / D_bg)
    cluster dosage, interval n assembled copies x cluster-interval depth / D_bg
    per-copy depth ratio     copy depth / D_bg (NOT copy-specific: reads of near-identical copies cross-map)
    NEG-                     single-copy proxy intervals held out of D_bg: expected 1
    setting ratio            median over individuals of (dosage at the strict setting / dosage at the permissive setting);
                             < 0.5 flags near-identical copies whose reads have low mapping quality
Summaries: median, IQR, 5th-95th percentile; min-max only as a reference column.
Structural-variant lookup (orthogonal check, never a new call): declared SV call rows (sample, contig, start0, end, svtype,
genotype) overlapping the cluster interval are counted per individual; absent table -> 'not declared'.
Units: depth ratio relative to single-copy background (copy equivalents per haploid genome); never copy number.
Coordinates: 0-based half-open (declared input base: --input-base 1 converts BED-like 1-based starts).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def summ(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    if not len(s):
        return dict(n=0, median=np.nan, IQR="", P5_P95="", min_max_reference_only="", cv=np.nan)
    return dict(n=len(s), median=s.median(), IQR=f"{s.quantile(.25):.3g}-{s.quantile(.75):.3g}",
                P5_P95=f"{s.quantile(.05):.3g}-{s.quantile(.95):.3g}", min_max_reference_only=f"{s.min():.3g}-{s.max():.3g}",
                cv=s.std() / s.mean() if s.mean() else np.nan)


def depth_dosage(depth: pd.DataFrame, intervals: pd.DataFrame, setting_order=None):
    """depth: sample, setting, interval_id, depth. intervals: interval_id, kind (background | neg | cluster | copy),
    cluster (cluster id for cluster / copy rows), n_assembled (cluster rows: assembled copies of the cluster).
    Returns (per individual x cluster x setting rows, per copy ratios)."""
    d = depth.merge(intervals, on="interval_id", how="left")
    if d.kind.isna().any():
        raise ValueError(f"depth rows of {d.kind.isna().sum()} interval(s) without a row in the interval table")
    rows, crow = [], []
    for (s, q), x in d.groupby(["sample", "setting"]):
        bg = x[x.kind == "background"].depth.astype(float)
        D = float(bg.median()) if len(bg) else np.nan
        base = dict(sample=s, setting=q, background_depth=D, n_background_intervals=len(bg))
        for r in x[x.kind == "neg"].itertuples():
            rows.append(dict(base, cluster="NEG-", interval_id=r.interval_id, n_assembled=1, n_measured=1,
                             dosage_gene_sum=r.depth / D if D > 0 else np.nan, dosage_interval=np.nan,
                             note="NEG- single-copy interval held out of the background: expected 1"))
        for c, g in x[x.kind.isin(["cluster", "copy"])].groupby("cluster"):
            cp = g[g.kind == "copy"]
            cl = g[g.kind == "cluster"]
            n = int(pd.to_numeric(cl.n_assembled, errors="coerce").iloc[0]) if len(cl) and pd.notna(cl.n_assembled.iloc[0]) else len(cp)
            for r in cp.itertuples():
                crow.append(dict(sample=s, setting=q, cluster=c, interval_id=r.interval_id, depth_ratio=r.depth / D if D > 0 else np.nan,
                                 note="not copy-specific (cross-mapping between near-identical copies)"))
            rows.append(dict(base, cluster=c, interval_id="", n_assembled=n, n_measured=len(cp),
                             dosage_gene_sum=(cp.depth.astype(float) / D).sum() if (D > 0 and len(cp)) else np.nan,
                             dosage_interval=(n * float(cl.depth.iloc[0]) / D) if (D > 0 and len(cl)) else np.nan,
                             note="" if D > 0 else "no background depth: NOT_TESTABLE"))
    return pd.DataFrame(rows), pd.DataFrame(crow)


def summaries(T, permissive=None, strict=None, flag_below=0.5):
    S = []
    for (c, q), x in T.groupby(["cluster", "setting"]):
        d = dict(cluster=c, setting=q, n_assembled=x.n_assembled.iloc[0])
        d.update({f"gene_sum_{k}": v for k, v in summ(x.dosage_gene_sum).items()})
        d.update({f"interval_{k}": v for k, v in summ(x.dosage_interval).items() if k in ("n", "median", "IQR", "P5_P95")})
        S.append(d)
    S = pd.DataFrame(S)
    if permissive and strict and len(T):
        a = T[T.setting == permissive].set_index(["sample", "cluster"]).dosage_gene_sum
        b = T[T.setting == strict].set_index(["sample", "cluster"]).dosage_gene_sum
        r = (b / a).groupby(level=1).median().rename(f"median_{strict}_over_{permissive}").reset_index()
        S = S.merge(r, on="cluster", how="left")
        S["setting_flag"] = np.where(S[f"median_{strict}_over_{permissive}"] < flag_below,
                                     f"{strict}/{permissive} < {flag_below}: near-identical copies, low-MAPQ reads dominate", "")
    return S


def sv_lookup(sv: pd.DataFrame | None, clusters: pd.DataFrame, samples):
    """Orthogonal check from declared SV calls: per individual x cluster, calls overlapping the cluster interval
    (cluster rows: cluster, contig, start0, end). Non-reference genotypes only. Missing table -> 'not declared'."""
    rows = []
    for c in clusters.itertuples():
        for s in samples:
            if sv is None:
                rows.append(dict(sample=s, cluster=c.cluster, orthogonal_check="not declared", n_sv_calls=np.nan, svtypes=""))
                continue
            x = sv[(sv["sample"].astype(str) == str(s)) & (sv.contig == c.contig) & (sv.start0 < c.end) & (sv.end > c.start0)]
            x = x[~x.genotype.astype(str).isin(["0/0", "0|0", "./.", ".", ""])]
            rows.append(dict(sample=s, cluster=c.cluster, orthogonal_check="SV calls looked up (declared table)", n_sv_calls=len(x),
                             svtypes=";".join(sorted(set(x.svtype.astype(str))))))
    return pd.DataFrame(rows)
