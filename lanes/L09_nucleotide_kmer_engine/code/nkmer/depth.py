"""K6-type DEPTH dosage (round F-C07b). Not a k-mer method: it uses where the mapper PLACED the reads.

Estimand (named in every row): "<unit> equivalents by depth" = assembled units of the reference interval x
(read depth over the interval / single-copy control depth of the same GC class), per haploid genome when the
controls are single copy per haploid genome. It measures the reads the mapper placed in the interval: reads of
copies that are missing from, or collapsed in, the reference pile up there (depth then reports sample copies in
units of the assembled copy); reads that map elsewhere or stay unmapped are lost. MAPQ 0 = the mapper could not
choose between copies: both values (MAPQ 0 included, MAPQ 0 excluded) are always written side by side.

Read source: the estimator only needs the target and control intervals, so it works on the REGION slice by
construction (read_source = regions); DepthIntervals.regions() is the region list, and its control windows are
the intervals of the same ControlSet that normalises the k-mer estimate.

DepthIntervals      target intervals + control intervals of a reference, tiled into windows with GC and callable
                    (non-N) length; bound to the reference by contig names + lengths + file hash.
DepthAccumulator    observer of stream.scan_records (same record stream as the k-mer counting: position + CIGAR):
                    aligned bases per window (coverage) and reads per window by midpoint (the historical W25 rule),
                    for all MAPQ and for MAPQ >= min_mapq. Per-fish checkpoint = one npz + manifest.
estimate_depth      ratio of sums: observed / sum(expected single-copy depth of the window's GC class x callable),
                    GC model swappable (normalise.GC_MODELS; default = the historical rule: top 0.5 % trimmed mean,
                    zeros kept), bootstrap over control windows for dispersion.
w25_depth_regression  the historical W25 depth formula exactly (copy_number.py): reads by midpoint x mean read
                    length / segment length, over the genome depth (mapped reads x read length / assembly length)
                    or the flank depth; no GC correction, no trimming (the historical depth estimate had none).
spanning_reads      reads that span an interval / a junction with a minimum anchor on each side (5S request R2).
kmer_depth_table    K2-type (k-mer) and K6-type (depth) estimates of the same fish and target in one table, each
                    with its estimand; no conversion between them.
PROPOSAL constants (settings block): depth_window_bp, depth_gc_classes, depth_min_callable, depth_min_mapq,
depth_min_controls_per_class, depth_trim_top, depth_bootstrap_draws.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import bamio, core
from .normalise import make_gc_model, gc_diagnostics, trimmed_mean_top
from .settings import Settings

DEPTH_SCHEMA = "nkmer-depthstore-1"


class DepthIntervals:
    """targets: [(target_id, contig, start0, end, n_units_reference, unit_name)] ; controls: [(contig, start0, end,
    label)] or a normalise.ControlSet (its .intervals). Windows are cut on the reference at `reference` (path)."""

    def __init__(self, targets, controls, reference, settings: Settings = None, control_set_name="", cache_dir=None):
        S = self.S = settings or Settings()
        self.reference = str(reference)
        fai = core.read_fai(self.reference)
        if fai is None:
            raise FileNotFoundError(f"no .fai next to the reference {reference}")
        self.contig_lengths = {c: v[0] for c, v in fai.items()}
        self.contig_order = list(fai)
        self.assembly_bp = int(sum(self.contig_lengths.values()))
        self.reference_sha256 = core.sha256_file(self.reference, memo_dir=cache_dir)
        if hasattr(controls, "intervals"):
            control_set_name = control_set_name or controls.name
            if controls.reference_sha256 and controls.reference_sha256 != self.reference_sha256:
                raise ValueError(f"control set {controls.name} was built on reference {controls.reference_sha256[:12]}..., "
                                 f"not on {self.reference} ({self.reference_sha256[:12]}...)")
            controls = controls.intervals
        self.control_set_name = control_set_name or "controls"
        self.targets = [(str(t[0]), str(t[1]), int(t[2]), int(t[3]), float(t[4]) if len(t) > 4 else 1.0,
                         str(t[5]) if len(t) > 5 else "unit") for t in targets]
        rows = []
        W = int(S.depth_window_bp)
        for kind, items in (("target", [(t[0], t[1], t[2], t[3]) for t in self.targets]),
                            ("control", [(c[3] if len(c) > 3 and c[3] else f"ctrl{i}", c[0], c[1], c[2]) for i, c in enumerate(controls)])):
            for owner, contig, s, e in items:
                if contig not in fai:
                    raise KeyError(f"{owner}: contig {contig} is not in the reference {reference}")
                e = min(int(e), self.contig_lengths[contig])
                seq = np.frombuffer(core.fetch(self.reference, fai, contig, s, e).upper(), np.uint8)
                n = max(1, int(round((e - s) / W)))
                edges = np.linspace(0, e - s, n + 1).round().astype(int) if (e - s) < 2 * W else np.r_[np.arange(0, e - s - W // 2, W), e - s]
                gcm = np.concatenate([[0], np.cumsum((seq == 67) | (seq == 71))])
                acgt = np.concatenate([[0], np.cumsum((seq == 65) | (seq == 67) | (seq == 71) | (seq == 84))])
                for a, b in zip(edges[:-1], edges[1:]):
                    call = int(acgt[b] - acgt[a])
                    rows.append((kind, owner, contig, s + int(a), s + int(b), call,
                                 (gcm[b] - gcm[a]) / call if call else np.nan))
        w = pd.DataFrame(rows, columns=["set", "owner", "contig", "start0", "end", "callable", "gc"])
        w["usable"] = w.callable >= S.depth_min_callable * (w.end - w.start0)
        w["gc_class"] = np.where(w.usable, np.round(w.gc.fillna(0) * S.depth_gc_classes), -1).astype(int)
        w = w.sort_values(["contig", "start0"], kind="stable").reset_index(drop=True)
        for c, g in w.groupby("contig"):
            if (g.start0.to_numpy()[1:] < g.end.to_numpy()[:-1]).any():
                raise ValueError(f"target and control windows overlap on {c}: a control interval lies inside a target (or twice in the list)")
        self.windows = w
        self.hash = core.sha256_bytes("nkmer-depthintervals-1", self.reference_sha256, w.to_csv(index=False),
                                      json.dumps(self.targets))[:20]

    def regions(self, pad=None):
        """The region list for the region-first read source (merged, sorted, padded by one window by default)."""
        from .regions import merge_regions
        pad = int(self.S.depth_window_bp) if pad is None else pad
        return merge_regions([(r.contig, r.start0, r.end) for r in self.windows.itertuples()], pad, self.contig_lengths,
                             self.contig_order)

    def check_header(self, references):
        """references: [(name, length)] of the read file. Raises when a window contig is missing or has another length."""
        d = dict(references)
        for c in self.windows.contig.unique():
            if d.get(c) != self.contig_lengths[c]:
                raise ValueError(f"contig {c}: length {d.get(c)} in the read file, {self.contig_lengths[c]} in the reference "
                                 f"of the intervals ({self.reference}): depth intervals are coordinates of ONE assembly version")


def _accumulate(starts, ends, bs, be, out):
    """Add to out[w] the overlap of blocks [bs, be) with sorted disjoint windows [starts, ends)."""
    i0 = np.searchsorted(ends, bs, side="right")
    i1 = np.searchsorted(starts, be, side="left")
    n = i1 - i0
    j = 0
    while True:
        sel = n > j
        if not sel.any():
            return
        w = i0[sel] + j
        ov = np.minimum(be[sel], ends[w]) - np.maximum(bs[sel], starts[w])
        np.add.at(out, w, ov)
        j += 1


class DepthAccumulator:
    """Observer: per window, aligned bases and reads by midpoint; [0] = every MAPQ, [1] = MAPQ >= min_mapq.

    Records dropped: unmapped / unplaced, secondary + supplementary (drop_flags), duplicates only when
    keep_duplicates is False (default True = the W25 rule for tandem arrays: PROPOSAL carried over)."""

    def __init__(self, intervals: DepthIntervals, store_path=None, source_id="", read_source="", min_mapq=None,
                 drop_flags=0x900, keep_duplicates=True, references=None):
        self.iv, self.store_path = intervals, store_path
        S = intervals.S
        mq = S.depth_min_mapq if min_mapq is None else min_mapq
        self.thresholds = tuple(sorted({int(x) for x in ([mq] if isinstance(mq, int) else mq) if int(x) > 0}))
        self.labels = ["MAPQ0_included"] + ["MAPQ0_excluded" if t == 1 else f"MAPQ{t}_or_more" for t in self.thresholds]
        self._thr = np.array(self.thresholds, np.int64)
        self.min_mapq = list(self.thresholds)
        self.drop = int(drop_flags) | 0x4 | (0 if keep_duplicates else 0x400)
        self.keep_duplicates = keep_duplicates
        self.mapq255_high = bool(getattr(S, "depth_mapq255_counts_as_high", False))
        if references is not None:
            intervals.check_header(references)
        w = intervals.windows
        self._per = {c: (g.index.to_numpy(), g.start0.to_numpy(np.int64), g.end.to_numpy(np.int64)) for c, g in w.groupby("contig", sort=False)}
        nW = len(w)
        nL = len(self.labels)
        self.bases = np.zeros((nL, nW), np.int64)
        self.mid = np.zeros((nL, nW), np.int64)
        self.n_placed = np.zeros(nL, np.int64)
        self.bases_placed = np.zeros(nL, np.int64)
        self.read_bases = np.zeros(nL, np.int64)
        self.identity = dict(schema=DEPTH_SCHEMA, source_id=source_id, read_source=read_source, intervals_hash=intervals.hash,
                             min_mapq=self.min_mapq, drop_flags=self.drop, reference_sha256=intervals.reference_sha256)
        self.complete = False
        self.stats = {}
        if store_path and os.path.exists(store_path + ".json") and os.path.exists(store_path):
            with open(store_path + ".json") as fh:
                man = json.load(fh)
            if all(man.get(a) == b for a, b in self.identity.items()) and man.get("complete"):
                z = np.load(store_path)
                self.bases, self.mid = z["bases"], z["mid"]
                self.n_placed, self.bases_placed, self.read_bases = z["n_placed"], z["bases_placed"], z["read_bases"]
                self.stats, self.complete = man.get("stats", {}), True
            else:
                raise ValueError(f"{store_path} holds depth counts of another source, interval set or policy; it is "
                                 "not overwritten: choose another path or delete it")

    def wants(self):
        return not self.complete

    def add(self, recs):
        per = {}
        for r in recs:
            fl = r[0]
            if fl & self.drop or r[2] < 0 or not r[4]:
                continue
            # number of thresholds this MAPQ passes; MAPQ 255 = "not available": only the MAPQ0_included column (F-C07c)
            hi = 0 if (r[3] == 255 and not self.mapq255_high) else int(np.searchsorted(self._thr, r[3], side="right"))
            L = len(r[5])
            self.n_placed[:hi + 1] += 1
            self.read_bases[:hi + 1] += L
            if r[1] not in self._per:
                continue
            lst = per.setdefault(r[1], ([], [], [], []))
            for s, e in bamio.aligned_blocks(r[2], r[4]):
                lst[0].append(s)
                lst[1].append(e)
                lst[2].append(hi)
            lst[3].append((r[2] + L // 2, hi))
        for c, (bs, be, hi, mids) in per.items():
            idx, starts, ends = self._per[c]
            bs, be, hi = np.asarray(bs, np.int64), np.asarray(be, np.int64), np.asarray(hi, np.int64)
            mp = np.array([x[0] for x in mids], np.int64)
            mh = np.array([x[1] for x in mids], np.int64)
            i = np.searchsorted(starts, mp, side="right") - 1
            ok = (i >= 0) & (mp < ends[np.maximum(i, 0)])
            for m in range(len(self.labels)):
                sel = hi >= m
                loc = np.zeros(idx.size, np.int64)
                _accumulate(starts, ends, bs[sel], be[sel], loc)
                self.bases[m, idx] += loc
                self.mid[m, idx] += np.bincount(i[ok & (mh >= m)], minlength=idx.size)

    def finish(self, stats):
        self.stats = {k: (int(v) if isinstance(v, (int, np.integer)) else v) for k, v in stats.items()}
        self.identity.update(source_id=self.identity["source_id"] or stats.get("source_id", ""),
                             read_source=self.identity["read_source"] or stats.get("read_source", ""))
        self.complete = True
        if self.store_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.store_path)) or ".", exist_ok=True)
            tmp = self.store_path + ".tmp.npz"
            np.savez_compressed(tmp, bases=self.bases, mid=self.mid, n_placed=self.n_placed,
                                bases_placed=self.bases_placed, read_bases=self.read_bases)
            os.replace(tmp, self.store_path)
            with open(self.store_path + ".json", "w") as fh:
                json.dump(dict(self.identity, complete=True, stats=self.stats), fh, indent=1)

    @property
    def read_source(self):
        return self.identity.get("read_source", "")




def estimate_depth(acc: DepthAccumulator, sample="", gc_model="class_trimmed_mean", measure="coverage", n_boot=None,
                   seed=20261130, gc_model_kw=None, with_diagnostics=True, approved_reference_sha256=None, assembly_version=""):
    """Depth dosage of every target of the accumulator's interval set. Returns (estimates, window table,
    normalisation diagnostics). measure = 'coverage' (aligned bases / callable bases) or 'midpoint' (reads whose
    midpoint lies in the window x mean read length / window length: the historical W25 counting rule)."""
    from .stream import check_reference_binding
    binding = check_reference_binding(acc.iv.reference_sha256, approved_reference_sha256, "estimate_depth")
    if binding == "bound" and not str(assembly_version).strip():
        binding = "NOT_BOUND"
    iv, S = acc.iv, acc.iv.S
    w = iv.windows
    n_boot = int(S.depth_bootstrap_draws if n_boot is None else n_boot)
    kw = (dict(trim_top=S.depth_trim_top, min_per_class=S.depth_min_controls_per_class)
          if gc_model in ("class_trimmed_mean", "class_median", "class_smooth") else {})
    kw.update(gc_model_kw or {})
    usable = w.usable.to_numpy()
    is_c = (w.set == "control").to_numpy() & usable
    gcc = w.gc_class.to_numpy()
    call = w.callable.to_numpy(float)
    length = (w.end - w.start0).to_numpy(float)
    rng = np.random.default_rng(seed)
    rows, diags = [], []
    wt = w.copy()
    MAPQ_LABEL = dict(enumerate(acc.labels))
    for m in range(len(acc.labels)):
        mean_len = acc.read_bases[m] / acc.n_placed[m] if acc.n_placed[m] else np.nan
        if measure == "coverage":
            obs, denom = acc.bases[m].astype(float), call
        elif measure == "midpoint":
            obs, denom = acc.mid[m] * mean_len, length
        else:
            raise ValueError("measure is 'coverage' or 'midpoint'")
        d = np.where(denom > 0, obs / np.maximum(denom, 1), np.nan)
        wt[f"depth_{MAPQ_LABEL[m]}"] = np.round(d, 4)
        model = make_gc_model(gc_model, **kw).fit(gcc[is_c], d[is_c])
        D, nsup, basis = model.depth(gcc)
        wt[f"expected_{MAPQ_LABEL[m]}"] = D
        wt[f"basis_{MAPQ_LABEL[m]}"] = basis
        if with_diagnostics:
            dg = gc_diagnostics(gcc[is_c], d[is_c], sample, iv.control_set_name, S.depth_trim_top,
                                S.depth_min_controls_per_class, unit=f"depth per window ({measure})")
            dg.insert(3, "mapq_policy", MAPQ_LABEL[m])
            dg.insert(4, "gc_model", getattr(model, "name", str(gc_model)))
            diags.append(dg)
        glob, _n = trimmed_mean_top(d[is_c], S.depth_trim_top) if is_c.any() else (np.nan, 0)
        # bootstrap over control windows: refit the GC model on resampled controls
        ci = np.flatnonzero(is_c)
        boots = []
        for _b in range(n_boot if ci.size else 0):
            pick = rng.choice(ci, ci.size, replace=True)
            boots.append(make_gc_model(gc_model, **kw).fit(gcc[pick], d[pick]).depth(gcc)[0])
        for tid, contig, s, e, n_units, unit in iv.targets:
            sel = ((w.owner == tid) & (w.set == "target")).to_numpy() & usable
            ok = sel & np.isfinite(D)
            expd = float((D[ok] * denom[ok]).sum())
            ratio = float(obs[ok].sum() / expd) if expd > 0 else np.nan
            per_w = obs[ok] / np.maximum(D[ok] * denom[ok], 1e-12) if ok.any() else np.zeros(0)
            br = np.array([obs[ok].sum() / (b[ok] * denom[ok]).sum() for b in boots if np.isfinite(b[ok]).all() and (b[ok] * denom[ok]).sum() > 0])
            flags = []
            n_un = int(sel.sum() - ok.sum())
            if n_un:
                flags.append("GC_CLASS_WITHOUT_CONTROLS")
            if any(str(x).startswith("nearest") for x in set(basis[ok])):
                flags.append("GC_NEAREST_CLASS")
            if int((w.owner == tid).sum() - sel.sum()):
                flags.append("WINDOWS_NOT_CALLABLE")
            if acc.read_source.startswith("regions"):
                flags.append("READ_SOURCE_REGIONS")
            if binding != "bound":
                flags.append("REFERENCE_NOT_BOUND")
            rows.append(dict(
                sample=sample, target=tid, estimator=f"K6_depth_{measure}", read_source=acc.read_source or "not declared",
                control_set=iv.control_set_name, gc_model=getattr(model, "name", str(gc_model)), mapq_policy=MAPQ_LABEL[m],
                assembly_version=assembly_version if binding == "bound" else "NOT_BOUND", reference_sha256=iv.reference_sha256,
                min_mapq=0 if m == 0 else acc.thresholds[m - 1], estimate=n_units * ratio if np.isfinite(ratio) else np.nan,
                depth_ratio=ratio, n_units_reference=n_units, unit=unit,
                depth_ratio_no_gc=float(obs[sel].sum() / (glob * denom[sel].sum())) if sel.any() and glob > 0 else np.nan,
                control_depth_global=glob, n_control_windows=int(is_c.sum()), n_target_windows=int(sel.sum()),
                control_centre=(f"{getattr(model, 'centre', getattr(model, 'name', ''))} (top trim {model.trim_top:g}, min {model.min_per_class} per class)"
                                if hasattr(model, "min_per_class") else f"{getattr(model, 'name', '')} {getattr(model, 'params', {})}"),
                control_zero_rule="zeros_kept",
                n_target_windows_unnormalised=n_un,
                window_ratio_q1=float(np.percentile(per_w, 25)) if per_w.size else np.nan,
                window_ratio_median=float(np.median(per_w)) if per_w.size else np.nan,
                window_ratio_q3=float(np.percentile(per_w, 75)) if per_w.size else np.nan,
                boot_n=int(br.size), boot_sd=float(n_units * br.std()) if br.size else np.nan,
                boot_lo=float(n_units * np.percentile(br, 2.5)) if br.size else np.nan,
                boot_hi=float(n_units * np.percentile(br, 97.5)) if br.size else np.nan,
                mean_read_length=round(float(mean_len), 2) if np.isfinite(mean_len) else np.nan,
                qc_flags=";".join(flags),
                estimand=(f"{unit} equivalents by depth per haploid genome: {n_units:g} assembled {unit}s x (depth of "
                          f"{contig}:{s + 1}-{e} / single-copy control depth of the same GC class); reads as placed "
                          f"by the mapper, {MAPQ_LABEL[m].replace('_', ' ')}; not a validated copy number")))
    est = pd.DataFrame(rows)
    return est, wt, (pd.concat(diags, ignore_index=True) if diags else pd.DataFrame())


def w25_depth_regression(n_mid_by_segment: dict, segment_bp: dict, units_by_segment: dict, mean_read_length,
                         n_mapped_genome=None, assembly_bp=None, flank_segment=None):
    """The historical W25 depth estimate (copy_number.py), exactly:
        depth of a segment = reads whose midpoint lies in it x mean read length / segment length
        genome depth D     = mapped reads x mean read length / assembly length
        copies             = sum over segments of [assembled units of the segment x depth / reference depth]
    reference depth = D (vs genome) and / or the depth of `flank_segment` (vs flanks). No GC correction and no
    trimming: the historical depth estimate had neither. Returns a dict with both values where computable."""
    d = {s: n_mid_by_segment[s] * mean_read_length / segment_bp[s] for s in segment_bp}
    out = dict(depth_by_segment=d)
    if n_mapped_genome is not None and assembly_bp:
        D = n_mapped_genome * mean_read_length / assembly_bp
        out.update(genome_depth=D, copies_depth_vs_genome=sum(units_by_segment[s] * d[s] / D for s in units_by_segment))
    if flank_segment is not None and d.get(flank_segment, 0) > 0:
        out.update(flank_depth=d[flank_segment],
                   copies_depth_vs_flanks=sum(units_by_segment[s] * d[s] / d[flank_segment] for s in units_by_segment))
    return out


def spanning_reads(records, intervals, min_anchor=0, min_mapq=0, max_clip=None, drop_flags=0x900):
    """Per interval (contig, start0, end[, label]); a junction is an interval with end == start0 (the point between
    start0 - 1 and start0):
      n_spanning        reads whose aligned reference span covers [start0 - min_anchor, end + min_anchor)
      n_clipped_inside  reads with a soft / hard clip whose clip point lies inside [start0, end] (a read that stops
                        at the junction with unaligned bases beyond it)
      n_ending_inside   reads that overlap the interval without spanning it and without a clip point inside
    Filters: MAPQ >= min_mapq; reads with more than max_clip clipped bases at either end are not counted as spanning
    (None = no clip filter). A deletion or N gap over the whole interval does not count as spanning (aligned blocks)."""
    iv = [(str(x[0]), int(x[1]), int(x[2]), str(x[3]) if len(x) > 3 else f"{x[0]}:{x[1]}-{x[2]}") for x in intervals]
    by = {}
    for i, (c, s, e, _l) in enumerate(iv):
        by.setdefault(c, []).append(i)
    res = [dict(label=l, contig=c, start0=s, end=e, n_spanning=0, n_clipped_inside=0, n_ending_inside=0, n_low_mapq=0)
           for c, s, e, l in iv]
    for r in records:
        if r[0] & (drop_flags | 0x4) or r[2] < 0 or not r[4] or r[1] not in by:
            continue
        rs, re_ = r[2], r[2] + bamio.ref_length(r[4])
        cl, cr = bamio.clip_lengths(r[4])
        blocks = None
        for i in by[r[1]]:
            _c, s, e, _l = iv[i]
            if re_ < s or rs > e or (re_ == s and e > s) or (rs == e and e > s):
                continue
            if r[3] < min_mapq:
                res[i]["n_low_mapq"] += 1
                continue
            a0, a1 = s - min_anchor, e + min_anchor
            if blocks is None:
                blocks = bamio.aligned_blocks(rs, r[4])
            if e == s and min_anchor < 1:
                a0, a1 = s - 1, e + 1            # a junction needs at least one aligned base on each side
            whole = any(bs <= a0 and be >= a1 for bs, be in blocks)     # ONE aligned block covers interval + anchors
            clip_ok = max_clip is None or (cl <= max_clip and cr <= max_clip)
            if whole and clip_ok:
                res[i]["n_spanning"] += 1
            elif (cl and s <= rs <= e) or (cr and s <= re_ <= e):
                res[i]["n_clipped_inside"] += 1
            else:
                res[i]["n_ending_inside"] += 1
    return pd.DataFrame(res)


class UnitMismatchError(ValueError):
    pass


def kmer_depth_table(kmer_rows: pd.DataFrame, depth_rows: pd.DataFrame, pairs=None, allow_unlike_units=False):
    """One table per fish and target with the K2-type (k-mer) and the K6-type (depth) estimates, each with its
    estimand. kmer_rows needs: sample, target, estimator, estimate, estimand (+ optional read_source, control_set,
    dispersion columns); depth_rows = output of estimate_depth. Nothing is converted or averaged: the columns
    `ratio_kmer_over_depth` / `difference` are filled only for the pairs listed in `pairs` =
    [(kmer estimator, depth estimator, mapq_policy)] whose estimands the caller declares comparable. A pair whose
    `unit` or `n_units_reference` differ between the two rows is REFUSED (UnitMismatchError; request R12: ratios
    between unlike units were formed across lanes before); allow_unlike_units=True keeps the row, flagged UNLIKE_UNITS."""
    k = kmer_rows.copy()
    k["method_type"] = "K2-type k-mer"
    d = depth_rows.copy()
    d["method_type"] = "K6-type depth"
    d["estimator"] = d.estimator + "|" + d.mapq_policy
    cols = ["sample", "target", "method_type", "estimator", "estimate", "read_source", "control_set", "estimand"]
    for c in cols:
        for t in (k, d):
            if c not in t.columns:
                t[c] = ""
    extra_k = [c for c in k.columns if c not in cols]
    extra_d = [c for c in d.columns if c not in cols and c != "mapq_policy"]
    long = pd.concat([k[cols + extra_k], d[cols + extra_d]], ignore_index=True, sort=False)
    comp = []
    for ke, de, mq in (pairs or []):
        a = k[k.estimator == ke].set_index(["sample", "target"]).estimate
        b = d[d.estimator == f"{de}|{mq}"].set_index(["sample", "target"]).estimate
        j = pd.concat([a.rename("kmer"), b.rename("depth")], axis=1).dropna().reset_index()
        j["unit_flag"] = ""
        if "unit" in k.columns and "unit" in d.columns:
            ua = k[k.estimator == ke].set_index(["sample", "target"])[["unit", "n_units_reference"]]
            ub = d[d.estimator == f"{de}|{mq}"].set_index(["sample", "target"])[["unit", "n_units_reference"]]
            for r in j.itertuples():
                x, y = ua.loc[(r.sample, r.target)], ub.loc[(r.sample, r.target)]
                if x["unit"] != y["unit"] or float(x["n_units_reference"]) != float(y["n_units_reference"]):
                    if not allow_unlike_units:
                        raise UnitMismatchError(f"{r.sample} / {r.target}: k-mer estimate in {x['n_units_reference']:g} {x['unit']}s, depth "
                                                f"estimate in {y['n_units_reference']:g} {y['unit']}s: no ratio between unlike units")
                    j.loc[r.Index, "unit_flag"] = "UNLIKE_UNITS"
        j["pair"] = f"{ke} vs {de}|{mq}"
        j["ratio_kmer_over_depth"] = j.kmer / j.depth
        j["difference"] = j.kmer - j.depth
        comp.append(j)
    return long, (pd.concat(comp, ignore_index=True) if comp else pd.DataFrame())
