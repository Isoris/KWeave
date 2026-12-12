"""LAYER 3 - read-count dosage (spec 05 section 4, spec 29 section 5). Uses a Layer-2 catalogue; never selects markers.

count_reads()      counts k-mer sets in a stream of read sequences; with a cache directory it counts ONLY the markers
                   that the store of that read source does not hold yet (a second call reads nothing). The cache
                   identity = read source + read policy (base-quality threshold, flag / duplicate / pair policy) + k;
                   each batch carries the marker-panel version and is reused only for the same panel version
                   (or for versions the caller declares compatible).
ControlDepth       GC-matched single-copy normalisation D_s(g): median count of the eligible control k-mers in the exact
                   GC-count bin, else in the nearest bins (flagged), else the global median (flagged as extrapolation).
estimate_dosage()  X = N / (D(GC) * q), aggregated inside independent regions (tracts, long tracts cut at
                   region_block_bp) and then across regions. Estimators per target type through one registry:
                     direct_q        spec 05 / 29: core markers (in every copy of the group, q occurrences per copy)
                     assembly_ratio  M129 K2 / K3 and M130 'core'. With core markers it equals direct_q. Without core
                                     markers it measures ONLY the copies that carry the shared markers used and is
                                     scaled by that number of copies (status ESTIMATED_SUBSET_OF_COPIES): a sequence
                                     subset, never the whole family
                     copy_presence   M129 K4 / K5: value on the 0 / 0.5 / 1 scale; DETECTED / NOT_DETECTED / UNRESOLVED
                     copy_sum        M130 fallback: sum of the copy values of the group's copies that have markers
mixture_estimate() y = A x over the copies of one group, solved (non-negative least squares) ONLY when A has full
                   column rank and an acceptable condition number, after merging copies that the panel cannot tell
                   apart into one component. Otherwise NOT_IDENTIFIABLE: no copy-specific number is produced.
Shared markers are reported as shared abundance and never allocated to one class.
A value is never an integer genotype. A missing count is NaN (NOT_COUNTED), a zero is a counted zero, and a copy with no
reads is NOT_DETECTED ("reference sequence not detected"): the engine never writes absence or loss.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import core
from .cache import CountStore, CacheReport
from .readers import ReadPolicy
from .settings import Settings
from .targets import CONTROL_CLASS


# ------------------------------------------------------------------------------------------------ read counting

def count_reads(kmer_sets, k, reads, cache_dir=None, source_id=None, target_set_hash="", settings: Settings = None,
                log=None, policy: ReadPolicy = None, panel_version="", compatible_panel_versions=(),
                panel_reference_sha256=None, approved_reference_sha256=None, read_source=None, bait=None):
    """Count canonical k-mers of `kmer_sets` (one uint64 array, or {name: array}) in `reads`.

    reads      an iterable of read sequences (str / bytes / core.ReadBatch), or a zero-argument callable that returns
               one. The caller supplies the reader (readers.FastxSource, readers.BamSource, or any stream); it is
               only opened when at least one marker is missing from the cache.
    source_id  required with cache_dir: a string that identifies the read set (sample + file fingerprint).
    policy     the ReadPolicy the stream was produced under (default: the policy of the source object, else the
               settings). It is part of the cache identity: another policy = another store, nothing is reused.
    panel_version / compatible_panel_versions
               cached batches are reused only when written for this panel version or one listed as compatible.
    panel_reference_sha256 / approved_reference_sha256
               when both are given and differ the call is refused before any read is opened: a panel built on
               another assembly version is never counted (see panel.require_reference for a panel folder).
    read_source  full | regions | regions+unmapped (explicit, else the source's attribute). Fix round F-C07c: it is part
               of the cache identity (stream.store_ident); a source without it is 'not declared' and is refused
               when a cache is used. bait: the BaitSet of a bait record store (containment checked automatically).
    Returns (counts with the shape of kmer_sets, CacheReport). Counts are exact occurrences on both strands."""
    from .stream import check_bait_containment, check_reference_binding, resolve_read_source, store_ident
    check_reference_binding(panel_reference_sha256, approved_reference_sha256, "count_reads")
    S = settings or Settings()
    single = not isinstance(kmer_sets, dict)
    sets = {"": np.asarray(kmer_sets, core.U64)} if single else {n: np.asarray(v, core.U64) for n, v in kmer_sets.items()}
    ks = np.unique(np.concatenate(list(sets.values()))) if sets else np.zeros(0, core.U64)
    source_id = source_id or getattr(reads, "source_id", None)
    check_bait_containment(reads, ks, k, bait, source_id)
    read_source = resolve_read_source(reads, read_source, cache=cache_dir is not None)
    policy = policy or getattr(reads, "policy", None) or ReadPolicy.from_settings(S)
    src_pol = getattr(reads, "policy", None)
    if src_pol is not None and src_pol != policy:
        raise ValueError(f"the read source applies policy {src_pol.key()} but {policy.key()} was declared")
    opener = reads if callable(reads) else (lambda: reads)
    if cache_dir is None:
        counts, n_reads, n_bases = core.count_read_stream(opener(), k, core.KmerIndex(ks), S.read_batch_bp, S.threads or None)
        rep = CacheReport("reads", str(source_id or "(unnamed stream)"), k, int(ks.size), 0, int(ks.size),
                          note=f"{n_reads:,} reads, {n_bases:,} bases; policy {policy.key()}; read_source {read_source}")
    else:
        if not source_id:
            raise ValueError("count_reads with a cache needs source_id (which read set is this?)")
        ident = store_ident(source_id, policy.key(), read_source)
        store = CountStore(cache_dir, "reads", core.sha256_bytes(ident), k, ident)
        versions = {panel_version, *compatible_panel_versions}
        counts, used = store.lookup(ks, panel_versions=versions)
        missing = ks[counts < 0]
        written, note = "", "read stream not opened"
        if missing.size:
            c, n_reads, n_bases = core.count_read_stream(opener(), k, core.KmerIndex(missing), S.read_batch_bp, S.threads or None)
            written = store.add_batch(missing, c, target_set_hash, None, None, dict(n_reads=n_reads, n_bases=n_bases),
                                      panel_version=panel_version)
            counts, _ = store.lookup(ks, panel_versions=versions)
            note = f"{n_reads:,} reads, {n_bases:,} bases read for the missing markers"
        rep = CacheReport("reads", ident, k, int(ks.size), int(ks.size - missing.size), int(missing.size),
                          used, written, store.dir, note + f"; policy {policy.key()}; panel version '{panel_version}'; "
                          f"read_source {read_source}")
    if log:
        log(rep.line())
    out = {n: counts[np.searchsorted(ks, v)] if v.size else np.zeros(0, np.int64) for n, v in sets.items()}
    return (out[""] if single else out), rep


# ------------------------------------------------------------------------------------------------ normalisation

class ControlDepth:
    """D_s(g): depth of single-copy controls per GC count g of a k-mer (spec 05 section 3.4)."""

    def __init__(self, gc, counts, k, settings: Settings):
        self.k, self.S = k, settings
        gc, counts = np.asarray(gc, np.int64), np.asarray(counts, float)
        keep = np.isfinite(counts)
        if not settings.control_include_zeros:
            keep &= counts > 0
        self.gc, self.c = gc[keep], counts[keep]
        self.n_controls = int(self.c.size)
        self.centre = getattr(settings, "control_centre", "median")
        if self.centre not in ("median", "trimmed_mean"):
            raise ValueError("control_centre is 'median' or 'trimmed_mean'")
        self.global_median = self._c(self.c) if self.c.size else float("nan")
        self._memo = {}

    def _c(self, v):
        """Centre of control counts: the median, or the mean after dropping the top control_trim_top share (W25 rule)."""
        if self.centre == "median":
            return float(np.median(v))
        v = np.sort(v)
        return float(v[:max(1, int(len(v) * (1.0 - self.S.control_trim_top)))].mean())

    def _bin(self, g):
        if g not in self._memo:
            out = (self.global_median, self.n_controls, "global_median_extrapolated")
            for w in range(0, self.S.gc_bin_window_max + 1):
                sel = np.abs(self.gc - g) <= w
                if sel.sum() >= self.S.gc_min_controls_per_bin:
                    out = (self._c(self.c[sel]), int(sel.sum()), "exact_bin" if w == 0 else f"nearest_bins_pm{w}")
                    break
            self._memo[g] = out
        return self._memo[g]

    def depth(self, gc, gc_matched=True):
        gc = np.asarray(gc, np.int64)
        if not gc_matched:
            return (np.full(gc.size, self.global_median), np.full(gc.size, self.n_controls),
                    np.full(gc.size, "global_median_not_gc_matched", object))
        u, inv = np.unique(gc, return_inverse=True)
        b = [self._bin(int(g)) for g in u]
        return (np.array([x[0] for x in b])[inv], np.array([x[1] for x in b])[inv],
                np.array([x[2] for x in b], dtype=object)[inv])

    def table(self, sample=""):
        rows = []
        for g in range(self.k + 1):
            sel = self.gc == g
            d, n, fb = self._bin(g)
            c = self.c[sel]
            rows.append(dict(sample=sample, gc_count=g, n_controls=int(sel.sum()),
                             median=float(np.median(c)) if c.size else np.nan,
                             q1=float(np.percentile(c, 25)) if c.size else np.nan,
                             q3=float(np.percentile(c, 75)) if c.size else np.nan,
                             depth_used=d, n_controls_used=n, fallback=fb))
        return pd.DataFrame(rows)


def _centre(v, S: Settings):
    v = np.sort(np.asarray(v, float))
    if v.size == 0:
        return np.nan
    if S.centre == "trimmed_mean":
        cut = int(np.floor(S.trim * v.size))
        return float(v[cut:v.size - cut].mean()) if v.size - 2 * cut > 0 else float(np.median(v))
    return float(np.median(v))


def _balanced(values, regions, S: Settings):
    """Centre inside each region, then centre across regions (overlapping words are one evidence region)."""
    if len(values) == 0:
        return np.nan, np.zeros(0)
    df = pd.DataFrame(dict(v=np.asarray(values, float), r=np.asarray(regions)))
    per = df.groupby("r", sort=True).v.apply(lambda x: _centre(x.to_numpy(), S)).to_numpy()
    return _centre(per, S), per


def region_keys(anchor, pos, k, S: Settings):
    """Region key per marker, formed on the markers actually used (anchor copy + position): tracts of overlapping
    words, long tracts cut at S.region_block_bp. Returns (region key, tract key, greedy non-overlap mask)."""
    codes = pd.factorize(np.asarray(anchor, object))[0].astype(np.int64)
    ts, rs, nonov = core.tracts(codes, np.asarray(pos, np.int64), k, S.region_block_bp)
    big = np.int64(1) << np.int64(40)
    return codes * big + rs, codes * big + ts, nonov


def _tract_balanced(values, sub, ctx):
    """(estimate, per-region values, n tracts, n words >= k bp apart = the historical count)."""
    reg, tr, nonov = region_keys(sub.anchor.to_numpy(), sub.pos.to_numpy(), ctx["k"], ctx["S"])
    est, per = _balanced(values, reg, ctx["S"])
    return est, per, int(np.unique(tr).size), int(nonov.sum())


# ------------------------------------------------------------------------------------------------ estimators

def _summ(est, per, sub, n_tracts=0, n_indep=0, status="ESTIMATED"):
    return dict(estimate=est, n_markers_used=int(len(sub)), n_regions=int(per.size), n_tracts=int(n_tracts),
                n_nonoverlap_markers=int(n_indep),
                region_q1=float(np.percentile(per, 25)) if per.size else np.nan,
                region_q3=float(np.percentile(per, 75)) if per.size else np.nan,
                region_min=float(per.min()) if per.size else np.nan, region_max=float(per.max()) if per.size else np.nan,
                status=status)


def est_direct_q(ctx):
    sub = ctx["markers"][ctx["markers"]["core"]]
    if sub.empty:
        return dict(estimate=np.nan, status="NO_CORE_MARKER", n_markers_used=0, n_regions=0,
                    note="no marker is in every copy of the group with one multiplicity: see the mixture table or the "
                         "marked-subset values in the marker table")
    est, per, nt, ni = _tract_balanced(sub.x / sub.q, sub, ctx)
    return _summ(est, per, sub, nt, ni)


def est_assembly_ratio(ctx):
    """M129 K2 / K3, M130 core. Core markers first (then it equals direct_q). Otherwise the markers shared by >= 2
    copies: they measure only the copies that carry them, so the value is scaled by that number of copies and
    labelled as a subset. (Until addendum 1 the subset ratio was multiplied by ALL copies of the group, which
    extrapolated it to copies that share no marker: fixture family G read 2.38 for a planted 1.5.)"""
    mk = ctx["markers"]
    sub, subset = mk[mk["core"]], False
    if sub.empty:
        sub, subset = mk[mk["n_targets"] >= 2], True
    if sub.empty:
        return dict(estimate=np.nan, status="NO_MULTICOPY_MARKER", n_markers_used=0, n_regions=0,
                    note="no marker shared by >= 2 copies of the group (divergent copies): see the mixture table, "
                         "copy_sum, or the per-copy rows")
    est, per, nt, ni = _tract_balanced(sub.x / sub.target_occurrences, sub, ctx)
    n = ctx["n_covered"](sub.index.to_numpy()) if subset else ctx["n_members"]
    out = _summ(n * est, n * per, sub, nt, ni, "ESTIMATED_SUBSET_OF_COPIES" if subset else "ESTIMATED")
    out["n_copies_covered"] = int(n)
    out["note"] = ("n copies x centre(N / (D x occurrences in the group)); measures the assembled sequences"
                   + (f"; SEQUENCE SUBSET: the markers used lie in {n} of {ctx['n_members']} copies and the value is the "
                      f"dosage of those {n} copies, not of the whole group" if subset else ""))
    return out


def est_copy_presence(ctx):
    sub = ctx["markers"][ctx["markers"]["q"] > 0]
    if sub.empty:
        return dict(estimate=np.nan, status="UNRESOLVED", n_markers_used=0, n_regions=0,
                    note="no copy-specific marker with one multiplicity")
    S = ctx["S"]
    est, per, nt, ni = _tract_balanced(sub.x / sub.q, sub, ctx)
    out = _summ(est, per, sub, nt, ni)
    if est >= S.presence_cut:
        out["status"] = "DETECTED"
    elif out["n_regions"] >= S.min_regions_resolved and not ctx["low_depth"]:
        out["status"] = "NOT_DETECTED"
    else:
        out["status"] = "UNRESOLVED"
    out["note"] = ("reference sequence of this copy; NOT_DETECTED = no read support for the assembled sequence "
                   "(a deletion or a divergent allele cannot be told apart), never 'absent'")
    return out


def est_copy_sum(ctx):
    vals = [v for v in ctx["member_copy_values"] if np.isfinite(v)]
    if not vals:
        return dict(estimate=np.nan, status="NO_ELIGIBLE_MARKER", n_markers_used=0, n_regions=0)
    # D3 (verify pass 12 Dec 2026): a sum over fewer copies than the group has is the dosage of those copies, not of the
    # group: status ESTIMATED_SUBSET_OF_COPIES, as assembly_ratio without core markers
    partial = len(vals) < ctx["n_members"]
    return dict(estimate=float(np.sum(vals)), status="ESTIMATED_SUBSET_OF_COPIES" if partial else "ESTIMATED", n_markers_used=0,
                n_regions=len(vals), n_copies_covered=len(vals),
                note=f"sum of copy values over {len(vals)} of {ctx['n_members']} copies with copy-specific markers (M130 fallback)"
                     + ("; SEQUENCE SUBSET: not the value of the whole group" if partial else ""))


ESTIMATORS = {"direct_q": est_direct_q, "assembly_ratio": est_assembly_ratio, "copy_presence": est_copy_presence,
              "copy_sum": est_copy_sum}


@dataclass
class DosageResult:
    estimates: pd.DataFrame       # sample_copy_estimates: one row per sample x level x group (+ control hold-out, shared)
    marker_counts: pd.DataFrame   # one row per sample x marker
    control_depth: pd.DataFrame   # one row per sample x GC count
    mixture: pd.DataFrame = field(default_factory=pd.DataFrame)   # components of groups, only where identifiable

    def write(self, outdir, prefix=""):
        import os
        os.makedirs(outdir, exist_ok=True)
        kw = dict(sep="\t", index=False, lineterminator="\n")
        self.estimates.to_csv(os.path.join(outdir, prefix + "sample_copy_estimates.tsv"), **kw)
        self.marker_counts.to_csv(os.path.join(outdir, prefix + "marker_counts.tsv"), **kw)
        self.control_depth.to_csv(os.path.join(outdir, prefix + "control_depth.tsv"), **kw)
        self.mixture.to_csv(os.path.join(outdir, prefix + "mixture_components.tsv"), **kw)


def align_counts(cat, counts) -> np.ndarray:
    """counts -> float array aligned to cat.markers; NaN = not counted. Accepts an aligned array, a Series indexed by
    k-mer string, or (kmer_int array, count array)."""
    m = cat.markers
    if isinstance(counts, pd.Series):
        return counts.reindex(m.kmer).to_numpy(float)
    if isinstance(counts, tuple):
        ks, c = np.asarray(counts[0], core.U64), np.asarray(counts[1], float)
        o = np.argsort(ks)
        ks, c = ks[o], c[o]
        out = np.full(len(m), np.nan)
        if ks.size:
            i = np.minimum(np.searchsorted(ks, m.kmer_int.to_numpy()), ks.size - 1)
            hit = ks[i] == m.kmer_int.to_numpy()
            out[hit] = c[i[hit]]
        return out
    a = np.asarray(counts, float)
    if a.size != len(m):
        raise ValueError("an array of counts must be aligned to cat.markers")
    return np.where(a < 0, np.nan, a)


def _normalise(cat, counts, S, gc_matched, ploidy_factor, censor_below):
    m = cat.markers
    N = align_counts(cat, counts)
    cens = np.zeros(len(m), bool)
    if censor_below is not None:
        cens = np.isfinite(N) & (N < censor_below)
        N = np.where(cens, np.nan, N)
    gc = m.gc_count.to_numpy()
    ctrl = (m.status == "CONTROL_OK").to_numpy()
    ctrl_targets = sorted(set(m.anchor_target[ctrl]))
    hold = set(ctrl_targets[S.control_holdout_every - 1::S.control_holdout_every]) if S.control_holdout_every else set()
    is_hold = ctrl & m.anchor_target.isin(hold).to_numpy()
    CD = ControlDepth(gc[ctrl & ~is_hold], N[ctrl & ~is_hold], cat.k, S)
    D, support, fb = CD.depth(gc, gc_matched)
    return N, cens, gc, CD, D, support, fb, N / (D * ploidy_factor), is_hold, hold


def estimate_dosage(cat, counts, sample="", settings: Settings = None, gc_matched=True, ploidy_factor=1.0,
                    scale="mean copies per haploid genome (controls and markers on both homologues)",
                    censor_below=None, mixture=True) -> DosageResult:
    """Per-group dosage of one sample from marker counts.

    ploidy_factor  1.0 when markers and controls have the same chromosome-copy multiplicity. For a hybrid where the
                   controls sit on both haplotypes and the markers on one parental haplotype, give 0.5 and say so in
                   `scale`. Values on different scales must never be compared.
    censor_below   counts below this are censored (set NaN, counted as n_censored): use it for an external count
                   database that drops low counts. The built-in counter keeps every count (zero is a real zero).
    mixture        also solve the copy mixture of every multi-copy group where it is identifiable (table .mixture)."""
    S = settings or Settings()
    m = cat.markers
    N, n_cens, gc, CD, D, support, fb, x, is_hold, hold = _normalise(cat, counts, S, gc_matched, ploidy_factor, censor_below)
    low_depth = not np.isfinite(CD.global_median) or CD.global_median < S.min_control_depth

    mc = pd.DataFrame(dict(sample=sample, kmer=m.kmer, status=m.status, target_class=m.target_class,
                           finest_level=m.finest_level, gc_count=gc, count=N, censored=n_cens,
                           depth_denominator=D, n_controls_in_bin=support, gc_fallback=fb, normalised=x))
    rows = []
    A = None

    def n_covered(idx):
        nonlocal A
        if A is None:
            A = cat.incidence_matrix()[0]
        return int((np.asarray(A[idx].sum(0)).ravel() > 0).sum())

    def flags_of(sel):
        f = []
        if low_depth:
            f.append("LOW_DEPTH")
        fbs = set(fb[sel])
        if any(s.startswith("nearest") for s in fbs):
            f.append("GC_NEAREST_BINS")
        if any(s.startswith("global_median_extrapolated") for s in fbs):
            f.append("GC_EXTRAPOLATED")
        return f

    def base_row(level, group, estimator, n_members, types, classes):
        return dict(sample=sample, level=level, group=group, target_types=types, target_classes=classes,
                    estimator=estimator, estimate=np.nan, scale=scale, n_members_reference=n_members, n_copies_covered=np.nan,
                    n_markers_eligible=0, n_markers_missing=0, n_markers_censored=0, n_markers_used=0, n_regions=0,
                    n_tracts=0, n_nonoverlap_markers=0,
                    region_q1=np.nan, region_q3=np.nan, region_min=np.nan, region_max=np.nan,
                    control_depth_global=CD.global_median, n_controls=CD.n_controls, control_centre=CD.centre,
                    control_zero_rule="zeros_kept" if S.control_include_zeros else "zeros_excluded", status="", qc_flags="", note="")

    carriers = cat.carriers
    T = {t.target_id: t for t in carriers}
    in_bg = dict(zip(cat.target_resolution.target_id, cat.target_resolution.in_background)) if len(cat.target_resolution) else {}
    finest = cat.levels[-1]
    copy_values = {}
    res = cat.resolvability
    for lv in reversed(cat.levels):             # finest first: copy values feed copy_sum
        spec = m[f"specific@{lv}"].to_numpy()
        grp = m[f"group@{lv}"].to_numpy()
        frame = pd.DataFrame(dict(x=x, q=m[f"q@{lv}"].to_numpy(), core=m[f"core@{lv}"].to_numpy(),
                                  target_occurrences=m.target_occurrences.to_numpy(), n_targets=m.n_targets.to_numpy(),
                                  pos=m.anchor_pos0.to_numpy(), anchor=m.anchor_target.to_numpy(), N=N, cens=n_cens))
        idx_by_group = pd.Series(np.flatnonzero(spec)).groupby(grp[spec]).apply(lambda s: s.to_numpy()).to_dict() if spec.any() else {}
        members_by_group = {}
        for t in carriers:
            if t.target_class == CONTROL_CLASS or not in_bg.get(t.target_id, True):
                continue
            g = t.level(lv) or (t.target_id if lv == finest else "")
            if g:
                members_by_group.setdefault(g, []).append(t.target_id)
        for r in (res[res.level == lv].itertuples() if len(res) else []):
            members = members_by_group.get(r.group, [])
            own = {T[i].estimator for i in members}
            types = {T[i].target_type for i in members}
            if len(own) == 1 and "" not in own:
                name = own.pop()
            elif lv == finest:
                name = "copy_presence"
            elif len(types) == 1:
                name = S.estimator_by_target_type.get(next(iter(types)), S.default_group_estimator)
            else:
                name = S.default_group_estimator
            if name not in ESTIMATORS:
                raise KeyError(f"unknown estimator '{name}' for group {r.group}; known: {sorted(ESTIMATORS)}")
            row = base_row(lv, r.group, name, len(members), r.target_types, r.target_classes)
            idx = idx_by_group.get(r.group, np.zeros(0, np.int64))
            sub = frame.iloc[idx]
            sub.index = idx
            counted = sub[np.isfinite(sub.N)]
            row.update(n_markers_eligible=int(len(sub)), n_markers_missing=int((~np.isfinite(sub.N) & ~sub.cens).sum()),
                       n_markers_censored=int(sub.cens.sum()))
            if name != "copy_sum" and len(sub) == 0:
                row.update(status="UNRESOLVED" if name == "copy_presence" else "NO_ELIGIBLE_MARKER",
                           note="no marker specific to this group at this level: not resolvable with this panel")
            elif name != "copy_sum" and len(counted) == 0:
                row.update(status="NOT_COUNTED", note="markers exist but none was counted in this read set (missing, not zero)")
            else:
                ctx = dict(markers=counted, n_members=len(members), S=S, low_depth=low_depth, k=cat.k, n_covered=n_covered,
                           member_copy_values=[copy_values.get(i, np.nan) for i in members])
                row.update(ESTIMATORS[name](ctx))
                fl = flags_of(counted.index.to_numpy()) if len(counted) else []
                if row["status"].startswith(("ESTIMATED", "DETECTED")) and name != "copy_sum":
                    if row["n_regions"] < S.min_regions_resolved:
                        fl.append("FEW_REGIONS")
                    e = row["estimate"]
                    if e > 0 and row["n_regions"] >= 2 and (row["region_min"] < S.discordant_region_ratio * e
                                                            or row["region_max"] > e / S.discordant_region_ratio):
                        fl.append("DISCORDANT_REGIONS")
                row["qc_flags"] = ";".join(fl)
            if lv == finest and members and all(T[i].no_copy_matching for i in members):
                # immunoglobulin / TCR loci (item KMER.PANEL.I070): no copy matching, no presence / non-detection call
                row.update(status="EXCLUDED_FROM_COPY_MATCHING", estimate=np.nan,
                           note="target flagged no_copy_matching (immunoglobulin / TCR locus): its words count for "
                                "group dosage only; no copy presence or non-detection is called, and a missing marker "
                                "here is never evidence about the copy")
            if lv == finest and len(members) == 1:
                copy_values[members[0]] = row["estimate"]
            rows.append(row)

    # hold-out controls: the normaliser checked on controls it did not use (expected 1.0)
    if is_hold.any():
        sel = is_hold & np.isfinite(N)
        row = base_row("control", "CONTROL_HOLDOUT", "holdout_ratio", len(hold), "control", CONTROL_CLASS)
        row.update(n_markers_eligible=int(is_hold.sum()), n_markers_missing=int((is_hold & ~np.isfinite(N)).sum()))
        if sel.any():
            est, per = _balanced(x[sel], m.anchor_target.to_numpy()[sel], S)
            row.update(_summ(est, per, m[sel], per.size, per.size))
            row.update(qc_flags=";".join(flags_of(np.flatnonzero(sel))), note="expected 1.0; one region = one hold-out control target")
        else:
            row.update(status="NOT_COUNTED")
        rows.append(row)

    # shared markers: abundance of the shared word, never allocated to a class
    sh = (m.status == "SHARED").to_numpy()
    if sh.any():
        inc = cat.incidence
        inc = inc[inc.kmer.isin(m.kmer[sh])]
        cls = inc.target_id.map(lambda i: T[i].target_class)
        key = cls.groupby(inc.kmer).apply(lambda s: "|".join(sorted(set(s))))
        keys = key.reindex(m.kmer[sh]).to_numpy()
        xs, ns = x[sh], N[sh]
        for g in sorted(set(keys)):
            sel = (keys == g)
            row = base_row("shared", g, "shared_abundance", 0, "", g)
            fin = sel & np.isfinite(ns)
            row.update(n_markers_eligible=int(sel.sum()), n_markers_missing=int((sel & ~np.isfinite(ns)).sum()),
                       n_markers_used=int(fin.sum()),
                       scale="occurrences of the shared word per haploid genome (not copies of any one class)")
            if fin.any():
                row.update(estimate=_centre(xs[fin], S), status="ESTIMATED",
                           note="shared sequence abundance; deliberately not allocated to one class")
            else:
                row.update(status="NOT_COUNTED")
            rows.append(row)

    est = pd.DataFrame(rows)
    lvl_rank = {lv: i for i, lv in enumerate(list(cat.levels) + ["control", "shared"])}
    est = est.sort_values(["level", "group"], key=lambda s: s.map(lvl_rank) if s.name == "level" else s).reset_index(drop=True)

    mix = []
    if mixture and len(res):
        for lv in cat.levels[:-1]:
            for r in res[res.level == lv].itertuples():
                if 2 <= r.n_members <= S.mixture_max_components:
                    mix.append(mixture_estimate(cat, counts, lv, r.group, sample=sample, settings=S, gc_matched=gc_matched,
                                                ploidy_factor=ploidy_factor, censor_below=censor_below,
                                                _norm=(N, x)))
    mixdf = pd.concat(mix, ignore_index=True) if mix else pd.DataFrame()
    return DosageResult(est, mc, CD.table(sample), mixdf)


# ------------------------------------------------------------------------------------------------ mixture / identifiability

def _group_members(cat, level, group):
    finest = cat.levels[-1]
    ids = [t.target_id for t in cat.carriers]
    in_bg = dict(zip(cat.target_resolution.target_id, cat.target_resolution.in_background)) if len(cat.target_resolution) else {}
    return [i for i, t in enumerate(cat.carriers)
            if t.target_class != CONTROL_CLASS and in_bg.get(t.target_id, True)
            and (t.level(level) or (t.target_id if level == finest else "")) == group], ids


def mixture_design(cat, level, group, statuses=("ACCEPT", "SHARED")):
    """Marker-by-component matrix of the copies of one group, from the clean markers whose carriers all lie in the
    group. Copies with identical columns (the panel cannot tell them apart) are merged into ONE component, whose
    unknown is the number of copies of that sequence type. Returns dict(A patterns, pattern index per marker, marker
    rows, components, rank, condition_number, identifiable)."""
    A, _mk, _ids = cat.incidence_matrix()
    members, ids = _group_members(cat, level, group)
    keep = cat.markers.status.isin(statuses).to_numpy()
    outside = np.setdiff1d(np.arange(A.shape[1]), members)
    n_out = np.asarray(A[:, outside].sum(1)).ravel() if outside.size else np.zeros(A.shape[0])
    sub = A[:, members]
    rows = np.flatnonzero(keep & (n_out == 0) & (np.asarray(sub.sum(1)).ravel() > 0))
    M = np.asarray(sub[rows].todense())
    comps, rep = [], []
    if M.size:
        _u, first, inv = np.unique(M.T, axis=0, return_index=True, return_inverse=True)
        inv = np.asarray(inv).ravel()
        order = np.argsort(first)
        for j in order:
            cols = np.flatnonzero(inv == j)
            comps.append("+".join(ids[members[c]] for c in cols))
            rep.append(cols[0])
        Mc = M[:, rep]
        P, pidx = np.unique(Mc, axis=0, return_inverse=True)
        pidx = np.asarray(pidx).ravel()
    else:
        Mc = P = np.zeros((0, 0))
        pidx = np.zeros(0, np.int64)
    rank = int(np.linalg.matrix_rank(P)) if P.size else 0
    full = P.size > 0 and rank == P.shape[1]
    cond = float(np.linalg.cond(P)) if full else float("inf")
    n_merged = [c.count("+") + 1 for c in comps]
    return dict(patterns=P, pattern_of_marker=pidx, marker_rows=rows, components=comps, n_copies_merged=n_merged,
                rank=rank, condition_number=cond, n_members=len(members))


def mixture_estimate(cat, counts, level, group, sample="", settings: Settings = None, gc_matched=True, ploidy_factor=1.0,
                     censor_below=None, _norm=None) -> pd.DataFrame:
    """Copies of each sequence type of one group, y = A x by non-negative least squares, ONLY where identifiable
    (full column rank, condition number <= Settings.mixture_max_condition, every pattern counted). One row per
    component plus a '(sum)' row. Where it is not identifiable the rows carry NOT_IDENTIFIABLE and no number."""
    from scipy.optimize import nnls
    S = settings or Settings()
    d = mixture_design(cat, level, group)
    if _norm is None:
        N, _c, _g, _CD, _D, _s, _f, x, _h, _hh = _normalise(cat, counts, S, gc_matched, ploidy_factor, censor_below)
    else:
        N, x = _norm
    base = dict(sample=sample, level=level, group=group, n_members_reference=d["n_members"],
                n_components=len(d["components"]), n_marker_patterns=int(d["patterns"].shape[0]), rank=d["rank"],
                condition_number=round(d["condition_number"], 3) if np.isfinite(d["condition_number"]) else np.inf)
    P, rows = d["patterns"], d["marker_rows"]
    out = []
    reason = ""
    b = None
    if not P.size:
        reason = "no clean marker confined to this group"
    elif d["rank"] < P.shape[1]:
        reason = "rank deficient: some components cannot be separated by any marker"
    elif d["condition_number"] > S.mixture_max_condition:
        reason = f"ill-conditioned (condition number above {S.mixture_max_condition})"
    else:
        m = cat.markers
        ok = np.isfinite(N[rows])
        reg, _tr, _nv = region_keys(m.anchor_target.to_numpy()[rows], m.anchor_pos0.to_numpy()[rows], cat.k, S)
        b = np.full(P.shape[0], np.nan)
        for p in range(P.shape[0]):
            sel = ok & (d["pattern_of_marker"] == p)
            if sel.any():
                b[p] = _balanced(x[rows][sel], reg[sel], S)[0]
        use = np.isfinite(b)
        if not use.all() and (not use.any() or np.linalg.matrix_rank(P[use]) < P.shape[1]):
            reason = "markers of a needed pattern were not counted in this read set (missing, not zero)"
            b = None
        else:
            P, b = P[use], b[use]
    if b is None:
        for c, n in zip(d["components"] or ["(none)"], d["n_copies_merged"] or [0]):
            out.append(dict(base, component=c, n_copies_merged=n, estimate=np.nan, status="NOT_IDENTIFIABLE", residual_rms=np.nan,
                            note=reason + "; report the group / tract abundance instead, no copy-specific dosage"))
        return pd.DataFrame(out)
    sol, _rn = nnls(P.astype(float), b)
    rms = float(np.sqrt(np.mean((P @ sol - b) ** 2)))
    for c, n, v in zip(d["components"], d["n_copies_merged"], sol):
        out.append(dict(base, component=c, n_copies_merged=n, estimate=float(v), status="MIXTURE_ESTIMATED", residual_rms=round(rms, 4),
                        note="copies of this sequence type per haploid genome" + ("; merged copies are not told apart" if n > 1 else "")))
    out.append(dict(base, component="(sum)", n_copies_merged=d["n_members"], estimate=float(sol.sum()), status="MIXTURE_ESTIMATED",
                    residual_rms=round(rms, 4), note="sum of the components = whole-group dosage"))
    return pd.DataFrame(out)


def identifiability(cat, level, statuses=("ACCEPT", "SHARED")) -> dict:
    """Can the dosages of the groups at `level` be separated with the clean markers (y = A x)? Rank and conditioning
    of the marker-by-group occurrence matrix. This only describes the panel; it does not deconvolve anything."""
    A, mk, tid = cat.incidence_matrix()
    keep = cat.markers.status.isin(statuses).to_numpy()
    car = cat.carriers
    tg = [t.level(level) or (t.target_id if level == cat.levels[-1] else "") for t in car]
    tg = ["" if t.target_class == CONTROL_CLASS else g for t, g in zip(car, tg)]
    names = sorted(set(tg) - {""})
    col = np.array([names.index(g) if g else -1 for g in tg])
    P = np.zeros((len(tid), len(names)))
    P[np.flatnonzero(col >= 0), col[col >= 0]] = 1
    B = np.unique((A[keep] @ P), axis=0) if keep.any() else np.zeros((0, len(names)))
    B = B[B.sum(1) > 0] if B.size else B
    rank = int(np.linalg.matrix_rank(B)) if B.size else 0
    cond = float(np.linalg.cond(B)) if B.size and rank == len(names) else float("inf")
    covered = (B > 0).any(0) if B.size else np.zeros(len(names), bool)
    return dict(level=level, groups=names, n_groups=len(names), n_marker_patterns=int(B.shape[0]), rank=rank,
                condition_number=cond, full_rank=rank == len(names),
                groups_without_marker=[n for n, c in zip(names, covered) if not c])
