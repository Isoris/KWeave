"""Normalisation as an explicit, swappable step (round F-C07b): control sets, GC models, diagnostics.

Counting never depends on this module. A normalisation = (a CONTROL SET, a GC MODEL): the counts (k-mers) or depths
(intervals) of the controls of one fish are turned into an expected single-copy depth per GC class, and every input
of that step is written out (control depth per GC class, number of controls per class, trimming, zero handling).

ControlSet        a named, versioned input: words and / or intervals, with its definition, source, reference hash,
                  the screen it passed (unique on which haplotypes) and its GC-class counts. Not fixed inside a
                  panel: the same target can be normalised with two or more control sets, side by side.
GC models         one interface: fit(gc_class, values) then depth(gc_class) -> (depth, n controls, basis).
                    class_trimmed_mean  the historical W25 k-mer rule: per GC class, drop the top 0.5 % of the
                                        control values, zeros KEPT, mean; a class is used only with >= min controls;
                                        a class without support takes the NEAREST supported class, and the basis
                                        says so (nearest_class:<g>), or, with on_sparse='flag', gets no depth
                    bin_median          the engine's ControlDepth (median in the exact class, else +-w classes,
                                        else the global median, each flagged)
                    global_trimmed_mean no GC correction (one trimmed mean)
                  A better model (a per-fish curve fitted on the controls, matching on GC and multiplicity) is one
                  more class in GC_MODELS; nothing else changes.
gc_diagnostics    per fish and control set: control depth by GC class, n controls, share of zero-count controls,
                  CV within class, whether the class is supported.
class_support     which GC classes of the TARGET words have fewer controls than the minimum: a target class without
                  enough controls is flagged, never normalised by silent borrowing.
Builders          controlset_from_words (the existing genome-wide unique-word controls, unchanged),
                  build_busco_controlset (complete single-copy BUSCO genes present once in BOTH haplotypes: exon or
                  gene words for k-mers, gene / exon intervals for depth).
"""
from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import core
from .settings import PROPOSED_SETTINGS

HISTORICAL_TRIM_TOP = 0.005          # W25 05_copy_number_kmer.py: v[:max(1, int(len(v) * 0.995))]
HISTORICAL_MIN_PER_CLASS = 200       # W25: class used only with >= 200 controls (after the trim)


def trimmed_mean_top(v, trim_top=HISTORICAL_TRIM_TOP, at_least_one=True):
    """Mean after dropping the top `trim_top` share (the W25 rule; zeros stay). Returns (mean, n kept)."""
    v = np.sort(np.asarray(v, float))
    n = int(len(v) * (1.0 - trim_top))
    if at_least_one:
        n = max(1, n)
    v = v[:n]
    return (float(v.mean()) if v.size else float("nan")), int(v.size)


# ------------------------------------------------------------------------------------------------ GC models

class ClassTrimmedMean:
    name = "class_trimmed_mean"

    centre = "trimmed_mean"

    def __init__(self, trim_top=HISTORICAL_TRIM_TOP, min_per_class=HISTORICAL_MIN_PER_CLASS, include_zeros=True,
                 on_sparse="nearest", centre=None):
        if on_sparse not in ("nearest", "flag"):
            raise ValueError("on_sparse is 'nearest' (historical; the basis names the class used) or 'flag' (no depth)")
        self.centre = centre or self.centre
        if self.centre not in ("trimmed_mean", "median"):
            raise ValueError("centre is 'trimmed_mean' or 'median'")
        self.trim_top, self.min_per_class, self.include_zeros, self.on_sparse = trim_top, min_per_class, include_zeros, on_sparse
        self.params = dict(model=self.name, centre=self.centre, trim_top=trim_top, min_per_class=min_per_class,
                           include_zeros=include_zeros, on_sparse=on_sparse)

    def _centre(self, v):
        """(centre, n used). trimmed_mean = the W25 rule; median = spec 05 section 4 (coarse at about 6 counts)."""
        if self.centre == "median":
            v = np.asarray(v, float)
            return (float(np.median(v)) if v.size else float("nan")), int(v.size)
        return trimmed_mean_top(v, self.trim_top)

    def fit(self, gc, values):
        gc, values = np.asarray(gc, np.int64), np.asarray(values, float)
        keep = np.isfinite(values)
        if not self.include_zeros:
            keep &= values > 0
        gc, values = gc[keep], values[keep]
        self.n_controls = int(values.size)
        self.by_class, self.n_by_class, self.n_input_by_class = {}, {}, {}
        for g in np.unique(gc):
            m, n = self._centre(values[gc == g])
            # fix round F-C07c (review D6): the support count is the model's OWN count (finite, zeros rule applied,
            # after the top trim), the same number that decides whether the class is used
            self.n_input_by_class[int(g)] = int((gc == g).sum())
            self.n_by_class[int(g)] = int(n)
            if n >= self.min_per_class:
                self.by_class[int(g)] = m
        self._gs = np.array(sorted(self.by_class), np.int64)
        v = np.sort(values)
        v = v[:int(len(v) * (1.0 - self.trim_top))]
        self.global_depth = (float(np.median(values)) if self.centre == "median" else float(v.mean())) if v.size else float("nan")
        return self

    def depth(self, gc):
        gc = np.asarray(gc, np.int64)
        if gc.size > 64:          # F-C07c (speed only): one value per distinct class, then mapped back
            u, inv = np.unique(gc, return_inverse=True)
            Du, nu, bu = self.depth(u)
            return Du[inv], nu[inv], bu[inv]
        D = np.full(gc.size, np.nan)
        n = np.zeros(gc.size, np.int64)
        basis = np.full(gc.size, "no_supported_class", object)
        if self._gs.size == 0:
            return D, n, basis
        for g in np.unique(gc):
            sel = gc == g
            if int(g) in self.by_class:
                D[sel], n[sel], basis[sel] = self.by_class[int(g)], self.n_by_class[int(g)], "exact_class"
            elif self.on_sparse == "nearest":
                near = int(self._gs[np.argmin(np.abs(self._gs - g))])
                D[sel], n[sel], basis[sel] = self.by_class[near], self.n_by_class[near], f"nearest_class:{near}"
            else:
                n[sel], basis[sel] = self.n_by_class.get(int(g), 0), "class_without_enough_controls"
        return D, n, basis


class ClassMedian(ClassTrimmedMean):
    """Per GC class: the MEDIAN of the control values (same class rule, same minimum). At about 6 counts per word the
    median is an integer: estimates move in steps of about 1/6 (request R01 of lane L17)."""
    name = "class_median"
    centre = "median"


class ClassSmooth(ClassTrimmedMean):
    """PROPOSAL (request R03): a per-fish smooth of the class centres, fitted on THIS fish's controls: weighted
    quadratic fit of the class centre on the GC class over the supported classes (weights = controls per class).
    Inside the supported range every class takes the fitted value (basis smooth_fit; a class with few controls
    borrows strength from the curve, and its own support is still reported by class_support). Outside the range:
    the value at the nearest supported edge, named outside_supported_range:<g>, or no depth with on_sparse='flag'.
    Never pooled over fish: the GC trend changes sign between fish."""
    name = "class_smooth"

    def fit(self, gc, values):
        super().fit(gc, values)
        self.params["model"] = self.name
        self._coef = None
        if self._gs.size >= 3:
            y = np.array([self.by_class[int(g)] for g in self._gs])
            w = np.sqrt(np.array([self.n_by_class[int(g)] for g in self._gs], float))
            self._mid = float(self._gs.mean())
            self._coef = np.polyfit(self._gs - self._mid, y, 2, w=w)
        return self

    def depth(self, gc):
        D, n, basis = super().depth(gc)
        if self._coef is None:
            return D, n, basis
        gc = np.asarray(gc, np.int64)
        lo, hi = int(self._gs.min()), int(self._gs.max())
        inside = (gc >= lo) & (gc <= hi)
        D[inside] = np.polyval(self._coef, gc[inside] - self._mid)
        basis[inside] = "smooth_fit"
        out = ~inside
        if out.any():
            edge = np.where(gc[out] < lo, lo, hi)
            if self.on_sparse == "nearest":
                D[out] = np.polyval(self._coef, edge - self._mid)
                basis[out] = np.array([f"outside_supported_range:{e}" for e in edge], dtype=object)
            else:
                D[out] = np.nan
                basis[out] = "class_outside_supported_range"
        return D, n, basis


class BinMedian:
    name = "bin_median"

    def __init__(self, settings=None, k=31):
        from .settings import Settings
        self.S, self.k = settings or Settings(), k
        self.params = dict(model=self.name, gc_min_controls_per_bin=self.S.gc_min_controls_per_bin,
                           gc_bin_window_max=self.S.gc_bin_window_max, include_zeros=self.S.control_include_zeros)

    def fit(self, gc, values):
        from .dosage import ControlDepth
        self._cd = ControlDepth(gc, values, self.k, self.S)
        self.n_controls, self.global_depth = self._cd.n_controls, self._cd.global_median
        return self

    def depth(self, gc):
        return self._cd.depth(gc, True)


class GlobalTrimmedMean:
    name = "global_trimmed_mean"

    def __init__(self, trim_top=HISTORICAL_TRIM_TOP, include_zeros=True):
        self.trim_top, self.include_zeros = trim_top, include_zeros
        self.params = dict(model=self.name, trim_top=trim_top, include_zeros=include_zeros)

    def fit(self, gc, values):
        v = np.asarray(values, float)
        v = v[np.isfinite(v)]
        if not self.include_zeros:
            v = v[v > 0]
        self.n_controls = int(v.size)
        v = np.sort(v)
        v = v[:int(len(v) * (1.0 - self.trim_top))]
        self.global_depth = float(v.mean()) if v.size else float("nan")
        return self

    def depth(self, gc):
        gc = np.asarray(gc)
        return (np.full(gc.size, self.global_depth), np.full(gc.size, self.n_controls, np.int64),
                np.full(gc.size, "global_not_gc_matched", object))


GC_MODELS = {m.name: m for m in (ClassTrimmedMean, ClassMedian, ClassSmooth, BinMedian, GlobalTrimmedMean)}


def make_gc_model(model="class_trimmed_mean", **kw):
    """A GC model by name (GC_MODELS) or an instance with fit / depth / params."""
    if isinstance(model, str):
        if model not in GC_MODELS:
            raise KeyError(f"unknown GC model '{model}'; known: {sorted(GC_MODELS)}")
        return GC_MODELS[model](**kw)
    return model


def gc_diagnostics(gc, values, sample="", control_set="", trim_top=HISTORICAL_TRIM_TOP,
                   min_per_class=HISTORICAL_MIN_PER_CLASS, unit="count"):
    """Per GC class of the controls of ONE fish: n, share of zeros, mean, trimmed mean (top trim), median, sd, CV,
    and whether the class has the minimum number of controls. One extra row gc_class = 'all'."""
    gc, values = np.asarray(gc, np.int64), np.asarray(values, float)
    ok = np.isfinite(values)
    gc, values = gc[ok], values[ok]
    rows = []

    def row(label, v):
        tm, nk = trimmed_mean_top(v, trim_top) if v.size else (np.nan, 0)
        mean = float(v.mean()) if v.size else np.nan
        sd = float(v.std()) if v.size else np.nan
        return dict(sample=sample, control_set=control_set, unit=unit, gc_class=label, n_controls=int(v.size),
                    share_zero=round(float((v == 0).mean()), 4) if v.size else np.nan, mean=mean,
                    trimmed_mean=tm, median=float(np.median(v)) if v.size else np.nan, sd=sd,
                    cv=round(sd / mean, 4) if v.size and mean > 0 else np.nan, n_after_trim=nk,
                    supported=bool(nk >= min_per_class), trim_top=trim_top, min_per_class=min_per_class)

    for g in np.unique(gc):
        rows.append(row(int(g), values[gc == g]))
    rows.append(row("all", values))
    return pd.DataFrame(rows)


def model_class_support(model, target_gc, weights=None):
    """Support of the GC classes of the target words as the FITTED MODEL sees them (fix round F-C07c, review D5 / D6):
    n_controls = the model's own count per class (finite values, its zero rule applied, after its top trim);
    supported = the class has its own depth in the model (no borrowing). One row per target GC class."""
    target_gc = np.asarray(target_gc, np.int64)
    w = np.ones(target_gc.size) if weights is None else np.asarray(weights, float)
    u = np.unique(target_gc)
    _D, nsup, basis = model.depth(u) if u.size else (np.zeros(0), np.zeros(0), np.zeros(0, object))
    rows = []
    for i, g in enumerate(u):
        if hasattr(model, "by_class"):
            n, ok = int(model.n_by_class.get(int(g), 0)), int(g) in model.by_class
        elif hasattr(model, "_cd"):
            n = int((model._cd.gc == g).sum())
            ok = str(basis[i]) == "exact_bin"
        else:
            n, ok = int(getattr(model, "n_controls", 0)), bool(np.isfinite(_D[i]))
        sel = target_gc == g
        rows.append(dict(gc_class=int(g), n_target_words=int(sel.sum()), target_weight=float(w[sel].sum()),
                         n_controls=n, supported=bool(ok), basis=str(basis[i])))
    d = pd.DataFrame(rows)
    if len(d):
        tot = d.target_weight.sum()
        d["share_of_target_weight"] = (d.target_weight / tot).round(5) if tot else np.nan
    return d


def borrow_flags(model, gc, basis, used):
    """Flags for every depth the model did NOT take from the word's own GC class (never silent): GC_NEAREST_CLASS,
    GC_EXTRAPOLATED (global / outside the supported range), GC_SMOOTH_BORROWED (curve value for a class without its
    own support). `used` = words that enter the estimate."""
    b = set(str(x) for x in pd.unique(basis[used]))
    f = []
    if any(x.startswith("nearest") for x in b):
        f.append("GC_NEAREST_CLASS")
    if any(x.startswith(("global_median_extrapolated", "outside_supported_range")) for x in b):
        f.append("GC_EXTRAPOLATED")
    if "smooth_fit" in b and hasattr(model, "by_class"):
        g = np.asarray(gc)[used & (basis == "smooth_fit")]
        if any(int(x) not in model.by_class for x in np.unique(g)):
            f.append("GC_SMOOTH_BORROWED")
    return f


def class_support(target_gc, control_gc, min_per_class=HISTORICAL_MIN_PER_CLASS, weights=None):
    """GC classes of the target words against the control set: per class the number of target words (or the sum of
    `weights`), the number of controls, and supported = controls >= min_per_class. A class that is not supported is
    FLAGGED here; what a GC model then does with it is named in its `basis` column, never silent."""
    target_gc, control_gc = np.asarray(target_gc, np.int64), np.asarray(control_gc, np.int64)
    w = np.ones(target_gc.size) if weights is None else np.asarray(weights, float)
    rows = []
    for g in np.unique(target_gc):
        sel = target_gc == g
        n = int((control_gc == g).sum())
        rows.append(dict(gc_class=int(g), n_target_words=int(sel.sum()), target_weight=float(w[sel].sum()),
                         n_controls=n, supported=n >= min_per_class))
    d = pd.DataFrame(rows)
    if len(d):
        tot = d.target_weight.sum()
        d["share_of_target_weight"] = (d.target_weight / tot).round(5) if tot else np.nan
    return d


# ------------------------------------------------------------------------------------------------ control sets

@dataclass
class ControlSet:
    name: str
    k: int = 31
    kmers: np.ndarray = field(default_factory=lambda: np.zeros(0, core.U64))   # canonical words (may be empty)
    intervals: list = field(default_factory=list)                              # [(contig, start0, end, label)]
    definition: str = ""
    source: str = ""
    reference_sha256: str = ""
    screen: str = ""              # which uniqueness screen the set passed (on which haplotypes)
    version: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.kmers = np.unique(np.asarray(self.kmers, core.U64))
        self.intervals = [(str(c), int(s), int(e), str(l[0]) if l else "") for c, s, e, *l in self.intervals]
        if not self.version:
            self.version = core.sha256_bytes("nkmer-controlset-1", self.name, self.k, self.kmers.tobytes(),
                                             json.dumps(self.intervals), self.reference_sha256)[:16]

    @property
    def gc(self):
        return core.gc_count(self.kmers, self.k)

    def gc_class_counts(self):
        g, n = np.unique(self.gc, return_counts=True)
        return {int(a): int(b) for a, b in zip(g, n)}

    def manifest(self):
        return dict(schema="nkmer-controlset-1", name=self.name, version=self.version, k=self.k,
                    n_words=int(self.kmers.size), n_intervals=len(self.intervals),
                    interval_bp=int(sum(e - s for _c, s, e, _l in self.intervals)), definition=self.definition,
                    source=self.source, reference_sha256=self.reference_sha256, screen=self.screen,
                    gc_class_counts=self.gc_class_counts(), meta=self.meta)

    def write(self, outdir):
        """<outdir>/<safe name>.controlset.json + .words.npy + .intervals.bed (names are case-safe)."""
        os.makedirs(outdir, exist_ok=True)
        base = os.path.join(outdir, core.safe_name(self.name))
        np.save(base + ".words.npy", self.kmers)
        with open(base + ".intervals.bed", "w", newline="\n") as fh:
            for c, s, e, l in self.intervals:
                fh.write(f"{c}\t{s}\t{e}\t{l}\n")
        with open(base + ".controlset.json", "w") as fh:
            json.dump(self.manifest(), fh, indent=1)
        return base + ".controlset.json"

    @classmethod
    def read(cls, manifest_path):
        with open(manifest_path) as fh:
            m = json.load(fh)
        base = manifest_path[:-len(".controlset.json")]
        iv = [(c, s, e, l) for c, s, e, l in core.read_bed(base + ".intervals.bed")] if os.path.exists(base + ".intervals.bed") else []
        cs = cls(m["name"], m["k"], np.load(base + ".words.npy"), iv, m["definition"], m["source"],
                 m["reference_sha256"], m["screen"], m["version"], m.get("meta", {}))
        if cs.kmers.size != m["n_words"]:
            raise ValueError(f"{manifest_path}: word file does not match the manifest")
        return cs


def controlset_from_words(name, kmers, k, reference_sha256="", definition="", source="", screen="", intervals=()):
    """The existing kind of control set, unchanged: a list of words that passed a uniqueness screen elsewhere."""
    return ControlSet(name, k, kmers, list(intervals), definition, source, reference_sha256, screen)


def read_busco_full_table(path):
    """BUSCO full_table.tsv -> DataFrame(busco_id, status, sequence, start, end, strand, score, length).
    Coordinates as BUSCO writes them (1-based inclusive); sequence may carry ':start-end' (stripped)."""
    rows = []
    with open(path, newline="") as fh:
        for r in csv.reader((l for l in fh if not l.startswith("#")), delimiter="\t"):
            if len(r) < 2:
                continue
            if r[1] in ("Missing",) or len(r) < 5:
                rows.append(dict(busco_id=r[0], status=r[1], sequence="", start=-1, end=-1, strand="", score=np.nan, length=-1))
                continue
            seq = r[2].split(":")[0]
            a, b = int(float(r[3])), int(float(r[4]))
            rows.append(dict(busco_id=r[0], status=r[1], sequence=seq, start=min(a, b), end=max(a, b),
                             strand=r[5] if len(r) > 5 else "", score=float(r[6]) if len(r) > 6 and r[6] else np.nan,
                             length=int(float(r[7])) if len(r) > 7 and r[7] else -1))
    return pd.DataFrame(rows)


def build_busco_controlset(full_tables: dict, reference, haplotypes: dict, k=31, word_haplotype=None, exons: dict = None,
                           cache_dir=None, name="BUSCO_single_copy_both_haplotypes", uppercase_only=False,
                           max_genes=0, settings=None, log=None, exclude_bed=None, **kw):
    """Control set from BUSCO full tables: genes 'Complete' (single copy) in EVERY haplotype table (same BUSCO id,
    once each). full_tables = {haplotype: full_table.tsv}; exons = optional {haplotype: [(contig, start0, end,
    busco_id)]} (words from exons, else from the gene interval). exclude_bed: genes overlapping it are dropped.
    Further keywords (exclusions, end_margin, alternate_references, alternate_unique): see
    controlsets.build_gene_controlset, which does the work. Returns (ControlSet, gene table)."""
    from .controlsets import build_gene_controlset
    from .markers import haplotype_of
    fai = core.read_fai(str(reference))
    if fai is None:
        raise FileNotFoundError(f"no .fai next to the reference {reference}")
    genes = {}
    for h, path in full_tables.items():
        t = read_busco_full_table(path)
        dup = set(t.busco_id[t.busco_id.duplicated(keep=False)])
        c = t[(t.status == "Complete") & ~t.busco_id.isin(dup)].copy()
        c["contig"] = [x if x in fai else next((y for y in fai if y.endswith(x) and haplotype_of(y, haplotypes) == h), x) for x in c.sequence]
        c["start0"] = c.start - 1
        genes[h] = c.rename(columns={"busco_id": "gene_id"})[["gene_id", "contig", "start0", "end", "strand"]]
    excl = dict(kw.pop("exclusions", None) or {})
    if exclude_bed:
        excl["exclude_bed"] = (exclude_bed, 0)
    cs, G = build_gene_controlset(genes, reference, haplotypes, k, word_haplotype, exons, cache_dir, name, uppercase_only, max_genes,
                                  settings, log, exclusions=excl or None, source="; ".join(f"{h}: {p_}" for h, p_ in full_tables.items()),
                                  gene_kind="BUSCO genes with status Complete (single copy)", **kw)
    G = G[G.kept].rename(columns={"gene_id": "busco_id"}).reset_index(drop=True)
    return cs, G


def compare_control_sets(estimates: pd.DataFrame, by=("sample", "target", "estimator"), value="estimate",
                         set_col="control_set"):
    """Side-by-side table of the same estimate under two or more control sets, with the per-fish agreement:
    for every pair of sets, ratio and difference (first / second). One row per `by` key."""
    wide = estimates.pivot_table(index=list(by), columns=set_col, values=value, aggfunc="first")
    sets = list(wide.columns)
    out = wide.copy()
    out.columns = [f"{value}@{s}" for s in sets]
    for i, a in enumerate(sets):
        for b in sets[i + 1:]:
            out[f"ratio:{a}/{b}"] = wide[a] / wide[b]
            out[f"difference:{a}-{b}"] = wide[a] - wide[b]
    return out.reset_index()


def agreement_summary(side_by_side: pd.DataFrame, by=("target", "estimator")):
    """Dispersion over fish of the control-set agreement columns: median, IQR, min, max of each ratio / difference."""
    cols = [c for c in side_by_side.columns if c.startswith(("ratio:", "difference:"))]
    rows = []
    for key, g in side_by_side.groupby(list(by), sort=False):
        key = key if isinstance(key, tuple) else (key,)
        for c in cols:
            v = g[c].to_numpy(float)
            v = v[np.isfinite(v)]
            if v.size:
                rows.append(dict(zip(by, key), agreement=c, n_fish=int(v.size), median=float(np.median(v)),
                                 q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)),
                                 min=float(v.min()), max=float(v.max())))
    return pd.DataFrame(rows)


_ = PROPOSED_SETTINGS  # the settings block stays the one place of defaults (depth / normalisation keys are added there)
