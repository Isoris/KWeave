"""LAYER 2 - marker incidence and specificity (spec 05 section 3, spec 29 section 2 object 3, spec 31 sections 2-4).

discover() enumerates every exact canonical k-mer of every target copy (never a consensus), keeps the copy-by-marker
incidence A[w, j] (integer occurrences) with source positions, screens every candidate against the whole reference
(exact count + positions, through the count cache) and against exclusion lists (FASTA of repeats such as SINE, BED of
reference intervals), and reports for every level (family / subfamily / locus / copy by default) which markers are
specific to one group, how many independent tracts and regions they form, and which groups / copies the panel can or
cannot separate. All candidates are kept, accepted or rejected, with the reason. No read is touched here.

Haplotypes (addendum 1, 2026-11-29). The reference may be a COMBINED file (e.g. Gar + Mac). `haplotypes` maps a
haplotype name to its contig-name prefix(es); incidence in the reference is then kept per haplotype
(ref_count@<hap>, ref_in_target@<hap>, off_target@<hap>). `background` says in which haplotypes an occurrence
outside the targets makes a marker off-target:
  "own"   (default) the haplotype(s) of the marker's own carrier copies: a Gar marker is evaluated in the Gar background
  "all"   every haplotype (reads of an F1 hybrid hold both)
  tuple   the named haplotype(s) only = the genome present in the reads (a population panel); copies of other
          haplotypes are then out of the background: they stay in the incidence but form no group
A word present in several haplotypes is never rejected for that reason: it is labelled in `haplotype_label`
(shared_between_haplotypes; cross_haplotype_offtarget when it lies outside every target in a haplotype that is
not in its background). The panel is bound to its reference: `panel_version` hashes the reference sha256, the
target set, k, the exclusion lists, the background and the settings; `approved_reference_sha256` refuses another file.

Vocabulary of `status`: ACCEPT (specific to one group at >= 1 level, genome-screened), SHARED (clean but carried by
several groups at every level: kept as shared abundance, never allocated), REJECT (reason given), CONTROL_OK /
CONTROL_REJECTED (single-copy control class), OUT_OF_BACKGROUND (no carrier copy in the background),
UNSCREENED (no reference given: specificity is not claimed).
Resolvability of a group: RESOLVED = at least Settings.min_regions_resolved independent regions (tracts, long tracts
cut at region_block_bp); FRAGILE = some specific marker but fewer regions; UNRESOLVED = none. The old rule
(>= 3 non-overlapping words) is reported beside it as `historical_min3` and decides nothing.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse

from . import core
from .cache import reference_counts
from .settings import Settings, ENGINE_VERSION
from .targets import TargetSet, CONTROL_CLASS, CONTEXT_TYPE

_BIG = np.int64(1) << np.int64(40)


@dataclass
class Catalogue:
    k: int
    targets: TargetSet
    levels: tuple
    markers: pd.DataFrame            # one row per candidate k-mer (column kmer_int kept in memory only)
    resolvability: pd.DataFrame      # per level and group
    separation: pd.DataFrame         # per level and pair of groups that share k-mers
    target_resolution: pd.DataFrame  # per target: finest level its marker set resolves, identical copies
    exclusion_impact: pd.DataFrame   # per class and source: markers before / removed / kept
    manifest: dict = field(default_factory=dict)
    cache_reports: list = field(default_factory=list)
    _arrays: dict = field(default_factory=dict, repr=False)

    @property
    def carriers(self):
        """Targets that carry markers (everything except context intervals), in catalogue order."""
        return [t for t in self.targets if t.target_type != CONTEXT_TYPE]

    @property
    def panel_version(self):
        return self.manifest.get("panel_version", "")

    @property
    def occurrences(self) -> pd.DataFrame:
        """kmer, target_id, pos0: every occurrence in every target copy (built on demand)."""
        a = self._arrays
        ids = np.array([t.target_id for t in self.carriers], dtype=object)
        return pd.DataFrame(dict(kmer=self.markers.kmer.to_numpy()[a["occ_m"]], target_id=ids[a["occ_t"]], pos0=a["occ_pos"]))

    @property
    def incidence(self) -> pd.DataFrame:
        """Sparse A[w, j]: kmer, target_id, haplotype of the copy, count, first_pos0 (built on demand)."""
        a = self._arrays
        ids = np.array([t.target_id for t in self.carriers], dtype=object)
        return pd.DataFrame(dict(kmer=self.markers.kmer.to_numpy()[a["inc_m"]], target_id=ids[a["inc_t"]],
                                 haplotype=np.array(a["t_hap_name"], dtype=object)[a["inc_t"]],
                                 count=a["inc_c"], first_pos0=a["inc_first"]))

    def panel(self, level, group=None) -> pd.DataFrame:
        m = self.markers
        sel = m[f"specific@{level}"]
        if group is not None:
            sel = sel & (m[f"group@{level}"] == group)
        return m[sel]

    def controls(self) -> pd.DataFrame:
        return self.markers[self.markers.status == "CONTROL_OK"]

    def incidence_matrix(self):
        """Sparse integer matrix A (markers x carrier targets) + marker k-mer strings + target ids (plain str)."""
        a = self._arrays
        if "A" not in a:
            a["A"] = sparse.csr_matrix((a["inc_c"], (a["inc_m"], a["inc_t"])),
                                       shape=(len(self.markers), len(self.carriers)), dtype=np.int64)
        return a["A"], self.markers.kmer.tolist(), [t.target_id for t in self.carriers]

    def write(self, outdir, prefix="", occurrences=None):
        """Write the tables. occurrences=None writes marker_occurrences.tsv only below 2,000,000 rows."""
        os.makedirs(outdir, exist_ok=True)
        p = lambda n: os.path.join(outdir, prefix + n)
        kw = dict(sep="\t", index=False, lineterminator="\n")
        self.markers.drop(columns=["kmer_int"]).to_csv(p("marker_candidates.tsv"), **kw)
        self.incidence.to_csv(p("marker_copy_incidence.tsv"), **kw)
        if occurrences or (occurrences is None and self._arrays["occ_m"].size <= 2_000_000):
            self.occurrences.to_csv(p("marker_occurrences.tsv"), **kw)
        self.resolvability.to_csv(p("resolvability.tsv"), **kw)
        self.separation.to_csv(p("separation.tsv"), **kw)
        self.target_resolution.to_csv(p("target_resolution.tsv"), **kw)
        self.exclusion_impact.to_csv(p("exclusion_impact.tsv"), **kw)
        acc = self.markers[self.markers.status.isin(["ACCEPT", "SHARED", "CONTROL_OK"])].drop(columns=["kmer_int"])
        acc.insert(0, "panel_version", self.panel_version)
        acc.to_csv(p("marker_panel.tsv"), **kw)
        with open(p("marker_panel.fa"), "w", newline="\n") as fh:
            for s, st in zip(acc.kmer, acc.status):
                fh.write(f">{s} {st}\n{s}\n")
        self.targets.to_tsv(p("targets.tsv"), p("targets_sequences.fa"))
        with open(p("run_manifest.json"), "w") as fh:
            json.dump(self.manifest, fh, indent=1)
        return outdir


def _inside_any(pos, k, starts, ends):
    """hit [pos, pos + k) lies fully inside at least one interval (intervals sorted by start; may overlap / nest)."""
    cummax = np.maximum.accumulate(ends)
    i = np.searchsorted(starts, pos, side="right") - 1
    return (i >= 0) & (cummax[np.maximum(i, 0)] >= pos + k)


def _overlaps_any(pos, k, starts, ends):
    """hit [pos, pos + k) overlaps at least one interval of a merged (disjoint, sorted) list."""
    i = np.searchsorted(starts, pos + k, side="left") - 1
    return (i >= 0) & (ends[np.maximum(i, 0)] > pos)


def _merge(iv):
    iv = sorted(iv)
    out = []
    for s, e in iv:
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return np.array([x[0] for x in out], np.int64), np.array([x[1] for x in out], np.int64)


def _named(x, default):
    """Normalise an exclusion / extra-reference argument to {name: path}."""
    if not x:
        return {}
    if isinstance(x, dict):
        return dict(x)
    if isinstance(x, (str, os.PathLike)):
        x = [x]
    return {os.path.splitext(os.path.basename(str(p)))[0] or f"{default}{i}": str(p) for i, p in enumerate(x)}


def haplotype_of(contig, haplotypes):
    """Name of the haplotype whose prefix the contig name starts with ('' when none)."""
    for name, pref in (haplotypes or {}).items():
        if contig.startswith(tuple([pref] if isinstance(pref, str) else pref)):
            return name
    return ""


def _nunique_per_group(g, key, G):
    """number of distinct `key` values per group id (vectorised)."""
    if g.size == 0:
        return np.zeros(G, np.int64)
    u = np.unique(np.stack([g, key], 1), axis=0)
    return np.bincount(u[:, 0], minlength=G)


def discover(tset: TargetSet, k=None, reference=None, cache_dir=None, exclude_fasta=None, exclude_bed=None,
             extra_references=None, settings: Settings = None, near_match=True, near_match_reference=False,
             log=None, haplotypes=None, background="own", approved_reference_sha256=None,
             offtarget_categories=None) -> Catalogue:
    """Build the marker catalogue of a target set. `reference` is a path to a FASTA (no default anywhere).

    exclude_fasta / exclude_bed / extra_references: a path, a list of paths or {name: path}. Extra references
    (conspecific / alternate genomes) are counted and reported (count@<name>) and never used as a filter.
    haplotypes: {name: contig prefix or prefixes} for a combined reference; background: "own", "all" or a tuple of
    haplotype names (see the module text). approved_reference_sha256: refuse any other reference file.
    Three states of a reference occurrence (F-C07b, 5S request R1): ON-TARGET (inside a target copy, a neutral
    context row, or a context row whose `context_of` names the word's own class / group), COMPETITOR (inside a
    context row whose `context_of` names ANOTHER class / group: columns competitor_occ, competitor_labels, reason
    competitor:<label>) and OFF-TARGET (everything else). Tolerances per state are Settings.offtarget_max_* and
    competitor_max_* (PROPOSAL settings; defaults = zero tolerance, unchanged behaviour).
    offtarget_categories: {name: BED path} of annotation layers; reported per word as off_target_in:<name> and
    off_target_uncategorised (information only, never a filter)."""
    S = settings or Settings()
    k = int(k or S.k)
    core.check_k(k)
    say = log or (lambda *_a: None)
    context = [t for t in tset if t.target_type == CONTEXT_TYPE]
    T = [t for t in tset if t.target_type != CONTEXT_TYPE]
    nT = len(T)
    if nT == 0:
        raise ValueError("empty target set")
    levels = tuple(tset.level_order or S.levels)
    finest = levels[-1]
    reports = []
    ref_sha = None
    if reference is not None:
        ref_sha = core.sha256_file(reference, memo_dir=cache_dir)
        if approved_reference_sha256 and ref_sha != approved_reference_sha256.lower():
            raise ValueError(f"reference {reference} has sha256 {ref_sha}, not the approved {approved_reference_sha256}: "
                             "a panel is bound to its approved reference")
    elif approved_reference_sha256:
        raise ValueError("approved_reference_sha256 given without a reference")

    # ---- haplotypes of the targets
    hap_names = list(haplotypes) if haplotypes else ["ref"]
    def t_hap_of(t):
        if not haplotypes:
            return "ref"
        return haplotype_of(t.contig, haplotypes) if t.has_interval else t.haplotype
    t_hap_name = [t_hap_of(t) for t in T]
    for t, h in zip(T, t_hap_name):
        if h and h not in hap_names:
            raise ValueError(f"{t.target_id}: haplotype '{h}' is not one of {hap_names}")
    t_hap = np.array([hap_names.index(h) if h else -1 for h in t_hap_name], np.int64)
    if isinstance(background, str):
        if background not in ("own", "all"):
            background = (background,)
    if not isinstance(background, str):
        background = tuple(background)
        bad = [b for b in background if b not in hap_names]
        if bad:
            raise ValueError(f"background {bad} is not among the haplotypes {hap_names}")
        in_bg_t = np.array([(h == "") or (h in background) for h in t_hap_name])
    else:
        in_bg_t = np.ones(nT, bool)

    # ---- 1. every occurrence of every valid k-mer in every target copy
    km_l, t_l, p_l, sm_l, nwin = [], [], [], [], np.zeros(nT, np.int64)
    for ti, t in enumerate(T):
        b = core.as_bytes(t.sequence)
        km, pos = core.kmers_of(b, k)
        nwin[ti] = km.size
        km_l.append(km)
        t_l.append(np.full(km.size, ti, np.int32))
        p_l.append(pos.astype(np.int32))
        if km.size:
            low = np.concatenate([[0], np.cumsum(np.frombuffer(b, np.uint8) >= 97)])
            sm_l.append(((low[pos + k] - low[pos]) / k).astype(np.float32))
        else:
            sm_l.append(np.zeros(0, np.float32))
    occ_km, occ_t, occ_pos, occ_sm = map(np.concatenate, (km_l, t_l, p_l, sm_l))
    del km_l, t_l, p_l, sm_l
    if occ_km.size == 0:
        raise ValueError(f"no target holds a valid {k}-mer")
    K, inv = np.unique(occ_km, return_inverse=True)
    del occ_km
    inv = inv.astype(np.int64)
    nM = K.size
    key, first, inc_c = np.unique(inv * nT + occ_t, return_index=True, return_counts=True)
    inc_m, inc_t, inc_first = key // nT, (key % nT).astype(np.int64), occ_pos[first].astype(np.int64)
    del key, first
    softmask = np.zeros(nM, np.float32)
    np.maximum.at(softmask, inv, occ_sm)
    del occ_sm

    def reducer(rows):
        """per-marker reductions over the incidence rows selected by `rows` (bool); markers without a row get fill."""
        m_, starts_ = inc_m[rows], None
        if m_.size:
            starts_ = np.flatnonzero(np.r_[True, m_[1:] != m_[:-1]])
        present = m_[starts_] if m_.size else np.zeros(0, np.int64)

        def red(fn, vals, fill, dtype=np.int64):
            out = np.full(nM, fill, dtype)
            if m_.size:
                out[present] = fn.reduceat(vals[rows], starts_)
            return out

        def first_of(vals, fill):
            out = np.full(nM, fill, np.int64)
            if m_.size:
                out[present] = vals[rows][starts_]
            return out
        return red, first_of

    all_rows = np.ones(inc_m.size, bool)
    red_all, _f = reducer(all_rows)
    n_targets_all = red_all(np.add, np.ones(inc_m.size, np.int64), 0)
    occ_total_all = red_all(np.add, inc_c, 0)
    bg_rows = in_bg_t[inc_t]
    red, first_of = reducer(bg_rows)
    n_targets = red(np.add, np.ones(inc_m.size, np.int64), 0)
    occ_total = red(np.add, inc_c, 0)
    has_bg = n_targets > 0
    anchor_t = first_of(inc_t, 0)
    anchor_pos = first_of(inc_first, 0)

    t_class = np.array([t.target_class for t in T], dtype=object)
    t_type = np.array([t.target_type for t in T], dtype=object)
    t_ctrl = t_class == CONTROL_CLASS
    t_hyp = np.array([t.hypothetical for t in T])
    t_int = np.array([t.has_interval for t in T])
    cls_names, cls_id = np.unique(t_class.astype(str), return_inverse=True)
    cmin, cmax = red_all(np.minimum, cls_id[inc_t], 0), red_all(np.maximum, cls_id[inc_t], 0)
    one_class = cmin == cmax
    role_names, role_id = np.unique(np.array([t.k_role for t in T]), return_inverse=True)
    rmin, rmax = red_all(np.minimum, role_id[inc_t], 0), red_all(np.maximum, role_id[inc_t], 0)
    hyp_only = red_all(np.minimum, t_hyp[inc_t].astype(np.int64), 0) == 1

    # ---- 2. genomic screen (exact counts + positions, cached), per haplotype
    screened = reference is not None
    nH = len(hap_names)
    ref_count_h = np.full((nM, nH), -1, np.int64)
    ref_in_h = np.full((nM, nH), -1, np.int64)
    off_h = np.full((nM, nH), -1, np.int64)
    ref_count = np.full(nM, -1, np.int64)
    off = np.full(nM, -1, np.int64)
    off_out = np.zeros(nM, np.int64)
    hap_label = np.full(nM, "", object)
    excl = np.full(nM, "", object)
    bed_named, fa_named, extra_named = _named(exclude_bed, "bed"), _named(exclude_fasta, "fasta"), _named(extra_references, "ref")
    cat_named = _named(offtarget_categories, "category")
    for what, d in (("exclusion BED", bed_named), ("exclusion FASTA", fa_named), ("off-target category", cat_named)):
        core.check_case_clash(d, what)          # names become column / file names (5S request R4)
    comp = np.zeros(nM, np.int64)
    comp_out = np.zeros(nM, np.int64)
    comp_lab = np.full(nM, "", object)
    cat_cols = {}
    off_pass = comp_pass = np.ones(nM, bool)
    excl_masks = {}
    other_contigs = []
    if screened:
        _ks, ref_count, (h_i, h_c, h_p), contigs, rep = reference_counts(
            K, k, reference, cache_dir, tset.hash(), True, S.scan_chunk_bp, log=log, threads=S.threads or None)
        reports.append(rep)
        say(rep.line())
        cidx = {c: i for i, c in enumerate(contigs)}
        if haplotypes:
            c_hap = np.array([hap_names.index(h) if (h := haplotype_of(c, haplotypes)) else -1 for c in contigs], np.int64)
            other_contigs = [c for c, h in zip(contigs, c_hap) if h < 0]
            if other_contigs:
                hap_names = hap_names + ["other"]
                c_hap[c_hap < 0] = nH
                nH += 1
        else:
            c_hap = np.zeros(len(contigs), np.int64)
        iv = {}
        for t in list(T) + [c for c in context if not c.context_of]:
            if t.has_interval:
                if t.contig not in cidx:
                    raise ValueError(f"{t.target_id}: contig {t.contig} is not in the reference {reference}")
                iv.setdefault(cidx[t.contig], []).append((t.start0, t.end))
        inside = np.zeros(h_i.size, bool)
        for c, lst in iv.items():
            lst.sort()
            s = np.array([x[0] for x in lst], np.int64)
            e = np.array([x[1] for x in lst], np.int64)
            sel = np.flatnonzero(h_c == c)
            inside[sel] = _inside_any(h_p[sel], k, s, e)
        hh = c_hap[h_c]
        # labelled context rows: on-target for words of the named class / group, competitor for every other word
        labels = sorted({c.context_of for c in context if c.context_of})
        comp_hit = np.zeros(h_i.size, bool)
        if labels:
            own_hit = np.zeros(h_i.size, bool)
            foreign = {}
            for lab in labels:
                t_match = np.array([(t.target_class == lab) or (t.target_id == lab) or any(g == lab for _l, g in t.levels) for t in T])
                # a word belongs (at least partly) to the label when ANY of its background carrier copies does:
                # a word shared by two classes is on-target in the territory of either (it stays SHARED, never allocated)
                m_match = red(np.maximum, t_match[inc_t].astype(np.int64), 0) == 1
                per = {}
                for c in context:
                    if c.context_of == lab and c.has_interval:
                        if c.contig not in cidx:
                            raise ValueError(f"{c.target_id}: contig {c.contig} is not in the reference {reference}")
                        per.setdefault(cidx[c.contig], []).append((c.start0, c.end))
                in_lab = np.zeros(h_i.size, bool)
                for c, lst in per.items():
                    lst.sort()
                    sel = np.flatnonzero(h_c == c)
                    in_lab[sel] = _inside_any(h_p[sel], k, np.array([x[0] for x in lst], np.int64), np.array([x[1] for x in lst], np.int64))
                own_hit |= in_lab & m_match[h_i]
                foreign[lab] = in_lab & ~m_match[h_i]
            inside |= own_hit
            for lab, f in foreign.items():
                f &= ~inside
                comp_hit |= f
                mm = np.bincount(h_i[f], minlength=nM) > 0
                comp_lab[mm] = comp_lab[mm] + lab + ","
        comp_h = np.bincount(h_i[comp_hit] * nH + hh[comp_hit], minlength=nM * nH).reshape(nM, nH)
        ref_count_h = np.bincount(h_i * nH + hh, minlength=nM * nH).reshape(nM, nH)
        ref_in_h = np.bincount(h_i[inside] * nH + hh[inside], minlength=nM * nH).reshape(nM, nH)
        # targets without coordinates: their occurrences are expected somewhere in their haplotype (or anywhere)
        seq_rows = (~t_int & ~t_hyp)[inc_t]
        seq_h = np.zeros((nM, nH), np.int64)
        named = seq_rows & (t_hap[inc_t] >= 0)
        np.add.at(seq_h, (inc_m[named], t_hap[inc_t][named]), inc_c[named])
        seq_any = np.zeros(nM, np.int64)
        anyh = seq_rows & (t_hap[inc_t] < 0)
        np.add.at(seq_any, inc_m[anyh], inc_c[anyh])
        off_h = np.clip(ref_count_h - ref_in_h - comp_h - seq_h, 0, None)
        # background of each marker
        B = np.zeros((nM, nH), bool)
        if background == "all":
            B[:] = True
        elif background == "own":
            r = t_hap[inc_t] >= 0
            B[inc_m[r], t_hap[inc_t][r]] = True
            B[~B.any(1)] = True
        else:
            B[:, [hap_names.index(b) for b in background]] = True
        off = np.clip((off_h * B).sum(1) - seq_any, 0, None)
        off_out = (off_h * ~B).sum(1)
        comp = (comp_h * B).sum(1)
        comp_out = (comp_h * ~B).sum(1)
        on_bg = np.maximum(occ_total, (ref_in_h * B).sum(1))
        off_pass = (off <= S.offtarget_max_occurrences) | (off <= S.offtarget_max_fraction * (on_bg + off))
        comp_pass = (comp <= S.competitor_max_occurrences) | (comp <= S.competitor_max_fraction * (on_bg + comp))
        if haplotypes:
            n_present = (ref_count_h > 0).sum(1)
            hap_label[:] = "own_haplotype_only"
            hap_label[n_present >= 2] = "shared_between_haplotypes"
            hap_label[off_out > 0] = "cross_haplotype_offtarget"
            hap_label[n_present == 0] = "not_in_reference"
        for name, path in bed_named.items():
            per, absent = {}, set()
            for c, s, e, _n in core.read_bed(path):
                if c in cidx:
                    per.setdefault(cidx[c], []).append((s, e))
                else:
                    absent.add(c)
            if absent:
                say(f"[warning] exclusion BED {name}: contigs not in the reference, ignored: {sorted(absent)[:5]}")
            hit = np.zeros(h_i.size, bool)
            for c, lst in per.items():
                s, e = _merge(lst)
                sel = np.flatnonzero(h_c == c)
                hit[sel] = _overlaps_any(h_p[sel], k, s, e)
            excl_masks[f"exclusion_bed:{name}"] = np.bincount(h_i[hit], minlength=nM) > 0
        if cat_named:
            off_hit = ~inside & ~comp_hit & B[h_i, hh]
            in_any = np.zeros(h_i.size, bool)
            for name, path in cat_named.items():
                per = {}
                for c, s_, e_, _n in core.read_bed(path):
                    if c in cidx:
                        per.setdefault(cidx[c], []).append((s_, e_))
                hit = np.zeros(h_i.size, bool)
                for c, lst in per.items():
                    s_, e_ = _merge(lst)
                    sel = np.flatnonzero(h_c == c)
                    hit[sel] = _overlaps_any(h_p[sel], k, s_, e_)
                cat_cols[f"off_target_in:{name}"] = np.bincount(h_i[off_hit & hit], minlength=nM)
                in_any |= hit
            cat_cols["off_target_uncategorised"] = np.bincount(h_i[off_hit & ~in_any], minlength=nM)
        del h_i, h_c, h_p, inside, hh, comp_hit
    elif bed_named:
        raise ValueError("an exclusion BED needs the reference (its coordinates are reference coordinates)")
    excl_kmers = np.zeros(0, core.U64)
    for name, path in fa_named.items():
        ek = np.unique(np.concatenate([core.kmers_of(s, k)[0] for _n, s in core.iter_fasta(path)] or [np.zeros(0, core.U64)]))
        excl_kmers = np.union1d(excl_kmers, ek)
        excl_masks[f"exclusion_fasta:{name}"] = np.isin(K, ek)
    excluded = np.zeros(nM, bool)
    for name, m in excl_masks.items():
        excl[m] = excl[m] + name + ";"
        excluded |= m
    extra_cols = {}
    for name, path in extra_named.items():
        _ks, c, _h, _ct, rep = reference_counts(K, k, path, cache_dir, tset.hash(), True, S.scan_chunk_bp, log=log,
                                                threads=S.threads or None)
        reports.append(rep)
        say(rep.line())
        extra_cols[f"count@{name}"] = c

    # ---- 3. sequence quality flags
    gc = core.gc_count(K, k)
    run, dimers = core.complexity(K, k)
    f_homo = run >= S.homopolymer_flag_run
    f_low = dimers <= S.low_complexity_max_dimers
    f_gc = (gc <= S.extreme_gc_margin) | (gc >= k - S.extreme_gc_margin)
    f_notref = (ref_count == 0) & ~hyp_only if screened else np.zeros(nM, bool)
    flags = np.full(nM, "", object)
    for name, m in (("homopolymer", f_homo), ("low_complexity", f_low), ("extreme_gc", f_gc), ("not_in_reference", f_notref)):
        flags[m] = flags[m] + name + ";"
    rej_flag = np.zeros(nM, bool)
    for name, m in (("homopolymer", f_homo), ("low_complexity", f_low)):
        if name in S.reject_flags:
            rej_flag |= m
    clean = off_pass & comp_pass & ~excluded & ~rej_flag if screened else np.zeros(nM, bool)
    tolerated = clean & ((off > 0) | (comp > 0)) if screened else np.zeros(nM, bool)

    # ---- 4. levels: group of each marker, specificity, prevalence, multiplicity, tracts and regions
    qmin, qmax = red(np.minimum, inc_c, 0), red(np.maximum, inc_c, 0)
    cols, res_frames, sep_frames, sep_skipped = {}, [], [], []
    spec_any = np.zeros(nM, bool)
    finest_level = np.full(nM, "", object)
    lvl_gid, lvl_names, lvl_status = {}, {}, {}
    ids = np.array([t.target_id for t in T], dtype=object)
    for lv in levels:
        lab = np.array([("" if (t_ctrl[i] or not in_bg_t[i]) else (t.level(lv) or (t.target_id if lv == finest else "")))
                        for i, t in enumerate(T)], dtype=object)
        names = np.array(sorted(set(lab) - {""}), dtype=object)
        G = names.size
        gid = np.full(nT, -1, np.int64)
        if G:
            has = lab != ""
            gid[has] = np.searchsorted(names, lab[has])
        lvl_gid[lv], lvl_names[lv] = gid, names
        gmin, gmax = red(np.minimum, gid[inc_t], -1), red(np.maximum, gid[inc_t], -1)
        single = (gmin == gmax) & (gmin >= 0)
        gsize = np.bincount(gid[gid >= 0], minlength=max(G, 1))
        g0 = np.maximum(gmin, 0)
        prev = np.where(single, n_targets / np.maximum(gsize[g0], 1), np.nan)
        q = np.where(single & (qmin == qmax), qmin, 0)
        specific = single & clean
        core_m = specific & (n_targets == gsize[g0]) & (q > 0)
        tract = np.full(nM, -1, np.int64)
        region = np.full(nM, -1, np.int64)
        nonov = np.zeros(nM, bool)
        core_region = np.full(nM, -1, np.int64)
        sel = np.flatnonzero(specific)
        if sel.size:
            ts, rs, nv = core.tracts(gmin[sel] * nT + anchor_t[sel], anchor_pos[sel], k, S.region_block_bp)
            tract[sel] = anchor_t[sel] * _BIG + ts
            region[sel] = anchor_t[sel] * _BIG + rs
            nonov[sel] = nv
            csel = np.flatnonzero(core_m)
            if csel.size:
                _ts, crs, _nv = core.tracts(gmin[csel] * nT + anchor_t[csel], anchor_pos[csel], k, S.region_block_bp)
                core_region[csel] = anchor_t[csel] * _BIG + crs
        reg_lab = np.full(nM, "", object)       # region label = anchor copy : first start position of the region
        if sel.size:
            reg_lab[sel] = ids[anchor_t[sel]].astype(str).astype(object) + ":" + (region[sel] % _BIG).astype(str).astype(object)
        cols[f"group@{lv}"] = np.where(single, names[g0] if G else "", "")
        cols[f"specific@{lv}"] = specific
        cols[f"prevalence@{lv}"] = np.round(prev, 4)
        cols[f"core@{lv}"] = core_m
        cols[f"q@{lv}"] = q
        cols[f"region@{lv}"] = reg_lab
        cols[f"nonoverlap@{lv}"] = nonov
        # competitor occurrences at this level: copies of OTHER groups that carry the word + labelled-context hits
        g_anchor = gid[anchor_t]
        orow = bg_rows & (gid[inc_t] >= 0) & (gid[inc_t] != g_anchor[inc_m])
        cols[f"competitor_occ@{lv}"] = (np.bincount(inc_m[orow], weights=inc_c[orow], minlength=nM).astype(np.int64) + comp)
        spec_any |= specific
        finest_level[specific] = lv
        if not G:
            continue

        # per group (vectorised)
        gm = gid[inc_t]
        okr = gm >= 0
        pairs = np.unique(inc_m[okr] * G + gm[okr])
        pm, pg = pairs // G, pairs % G
        diag = np.bincount(pg, minlength=G)
        near, near_n = np.full(G, -1), np.zeros(G, np.int64)
        per_marker_groups = np.bincount(pm, minlength=nM)
        n_pairs = int((per_marker_groups.astype(np.float64) ** 2).sum())
        if n_pairs <= S.separation_max_pairs:
            M = sparse.csr_matrix((np.ones(pm.size, np.int64), (pm, pg)), shape=(nM, G))
            Sh = (M.T @ M).tocoo()
            off_d = Sh.row != Sh.col
            ra, rb, rn = Sh.row[off_d], Sh.col[off_d], Sh.data[off_d]
            del M, Sh
            if rn.size:                      # nearest competitor: most shared words, lowest index on ties (vectorised)
                o = np.lexsort((rb, -rn, ra))
                firsts = o[np.r_[True, ra[o][1:] != ra[o][:-1]]]
                near[ra[firsts]], near_n[ra[firsts]] = rb[firsts], rn[firsts]
                up = ra < rb
                if int(up.sum()) <= S.separation_max_rows:
                    a_, b_, n_ = ra[up], rb[up], rn[up]
                    sep_frames.append(pd.DataFrame(dict(
                        level=lv, group_a=names[a_], group_b=names[b_], n_shared=n_, n_only_a=diag[a_] - n_,
                        n_only_b=diag[b_] - n_, jaccard=np.round(n_ / (diag[a_] + diag[b_] - n_), 6),
                        note=np.where((n_ == diag[a_]) & (n_ == diag[b_]), "identical k-mer sets: this panel cannot tell them apart", ""))))
                else:
                    sep_skipped.append(dict(level=lv, pairs_of_groups_sharing_words=int(up.sum()),
                                            note="separation rows not written (too many); nearest competitor is computed"))
        else:
            sep_skipped.append(dict(level=lv, shared_word_pairs=n_pairs, note="separation and nearest competitor not computed"))
        n_spec = np.bincount(gmin[specific], minlength=G)
        n_core = np.bincount(gmin[core_m], minlength=G)
        n_nonov = np.bincount(gmin[specific & nonov], minlength=G)
        n_tr = _nunique_per_group(gmin[specific], tract[specific], G)
        n_reg = _nunique_per_group(gmin[specific], region[specific], G)
        n_reg_core = _nunique_per_group(gmin[core_m], core_region[core_m], G)
        max_share = np.zeros(G)
        if specific.any():
            rr = pd.DataFrame(dict(g=gmin[specific], r=region[specific])).value_counts().reset_index(name="n")
            mx = rr.groupby("g").n.max()
            max_share[mx.index.to_numpy()] = mx.to_numpy() / np.maximum(n_spec[mx.index.to_numpy()], 1)
        srow = specific[inc_m] & okr
        n_mem_spec = np.bincount(np.unique(gm[srow] * nT + inc_t[srow]) // nT, minlength=G)
        if not screened:
            status = np.full(G, "UNSCREENED", object)
        else:
            status = np.where(n_reg >= S.min_regions_resolved, "RESOLVED", np.where(n_spec >= 1, "FRAGILE", "UNRESOLVED")).astype(object)
        memb = pd.DataFrame(dict(g=gid[gid >= 0], ty=t_type[gid >= 0], cl=t_class[gid >= 0]))
        agg = memb.groupby("g").agg(ty=("ty", lambda x: "|".join(sorted(set(x)))), cl=("cl", lambda x: "|".join(sorted(set(x)))))
        lvl_status[lv] = dict(zip(names.tolist(), status.tolist()))
        res_frames.append(pd.DataFrame(dict(
            level=lv, group=names, n_members=gsize[:G], target_types=agg.ty.reindex(range(G)).to_numpy(),
            target_classes=agg.cl.reindex(range(G)).to_numpy(), n_candidate_kmers=diag, n_specific=n_spec, n_core=n_core,
            n_tracts_specific=n_tr, n_regions_specific=n_reg, n_regions_core=n_reg_core, max_region_share=np.round(max_share, 3),
            n_nonoverlap_specific=n_nonov, historical_min3=n_nonov >= S.historical_min_nonoverlap,
            n_members_with_specific=n_mem_spec,
            dosage_basis=np.where(n_core > 0, "core", np.where(n_spec > 0, "marked_subset_only", "none")),
            nearest_competitor=np.where(near >= 0, names[np.maximum(near, 0)], ""), n_shared_with_nearest=near_n,
            status=status)))

    # ---- 5. status and reason
    is_ctrl_marker = one_class & (cls_names[cmin] == CONTROL_CLASS)
    own_count = (ref_count_h * B).sum(1) if screened else np.full(nM, -1)
    control_ok = is_ctrl_marker & (n_targets_all == 1) & (occ_total_all == 1) & clean & (own_count == S.control_expected_ref_count)
    status = np.full(nM, "REJECT", object)
    reason = np.full(nM, "", object)
    if not screened:
        status[:] = "UNSCREENED"
        reason[:] = "no reference given: specificity not claimed;"
    else:
        for name, m in (("off_target", ~off_pass), ("homopolymer", f_homo & rej_flag), ("low_complexity", f_low & rej_flag)):
            reason[m] = reason[m] + name + ";"
        cm_ = ~comp_pass
        if cm_.any():
            reason[cm_] = reason[cm_] + "competitor:" + np.array([x.rstrip(",") for x in comp_lab[cm_]], dtype=object) + ";"
        reason[excluded] = reason[excluded] + excl[excluded]
        shared = clean & ~spec_any & ~is_ctrl_marker & has_bg
        status[shared] = "SHARED"
        reason[shared] = reason[shared] + "carried by more than one group at every level;"
        status[spec_any & ~is_ctrl_marker] = "ACCEPT"
        oob = ~has_bg & ~is_ctrl_marker
        status[oob] = "OUT_OF_BACKGROUND"
        reason[oob] = reason[oob] + "no carrier copy in the background haplotype(s);"
        status[is_ctrl_marker] = "CONTROL_REJECTED"
        bad_c = is_ctrl_marker & ~control_ok
        m = bad_c & (own_count != S.control_expected_ref_count)
        reason[m] = reason[m] + "control_ref_count_not_expected;"
        m = bad_c & ((n_targets_all > 1) | (occ_total_all > 1))
        reason[m] = reason[m] + "control_kmer_repeated_in_controls;"
        status[control_ok] = "CONTROL_OK"
    mixed_ctrl = ~one_class & (red_all(np.maximum, t_ctrl[inc_t].astype(np.int64), 0) == 1)
    reason[mixed_ctrl] = reason[mixed_ctrl] + "shared_between_control_and_target;"

    hap_cols = {}
    if haplotypes and screened:
        for hi, h in enumerate(hap_names):
            hap_cols[f"ref_count@{h}"] = ref_count_h[:, hi]
            hap_cols[f"ref_in_target@{h}"] = ref_in_h[:, hi]
            hap_cols[f"off_target@{h}"] = off_h[:, hi]
        hap_cols["off_target_outside_background"] = off_out
        hap_cols["haplotype_label"] = hap_label
    ref_in = ref_in_h.sum(1) if screened else np.full(nM, -1, np.int64)
    markers = pd.DataFrame(dict(
        kmer=core.decode_kmers(K, k), kmer_int=K, k=k, gc_count=gc, max_homopolymer=run, distinct_dimers=dimers,
        softmask_frac=np.round(softmask, 3), target_class=np.where(one_class, cls_names[cmin], "(several)"),
        k_role=np.where(rmin == rmax, role_names[rmin], "(several)"),
        n_targets=n_targets, target_occurrences=occ_total, n_targets_all_haplotypes=n_targets_all,
        anchor_target=np.where(has_bg, ids[anchor_t], ""), anchor_pos0=anchor_pos,
        ref_count=ref_count, ref_in_target=ref_in, off_target=off, competitor_occ=comp,
        competitor_occ_outside_background=comp_out, competitor_labels=np.array([x.rstrip(",") for x in comp_lab], dtype=object),
        leakage_tolerated=tolerated, **cat_cols, **hap_cols, **extra_cols,
        excluded_by=excl, quality_flags=flags, **cols, finest_level=finest_level, status=status, reason=reason))
    for c in ("ref_count", "ref_in_target", "off_target"):
        markers[c] = markers[c].where(markers[c] >= 0).astype("Int64")

    # ---- 6. near-match audit (one substitution) for accepted markers: information, never a rejection
    markers["near_other_class"] = 0
    markers["near_same_class"] = 0
    markers["near_exclusion"] = 0
    acc = np.flatnonzero(status == "ACCEPT")
    if near_match and acc.size:
        n_oc, n_sc, n_ex = np.zeros(acc.size, np.int32), np.zeros(acc.size, np.int32), np.zeros(acc.size, np.int32)
        own = np.where(one_class, cmin, -1)
        neigh_all = []
        for j in range(k):
            for x in (1, 2, 3):
                nb = core.canonical_int(K[acc] ^ core.U64(x << (2 * j)), k)
                i = np.minimum(np.searchsorted(K, nb), nM - 1)
                hit = K[i] == nb
                oc = hit & ((own[i] != own[acc]) | (own[i] < 0))
                n_oc += oc
                n_sc += hit & ~oc
                if excl_kmers.size:
                    e = np.minimum(np.searchsorted(excl_kmers, nb), excl_kmers.size - 1)
                    n_ex += excl_kmers[e] == nb
                if near_match_reference:
                    neigh_all.append(nb[~hit])
        markers.loc[acc, "near_other_class"] = n_oc
        markers.loc[acc, "near_same_class"] = n_sc
        markers.loc[acc, "near_exclusion"] = n_ex
        if near_match_reference and screened:
            nb_u = np.unique(np.concatenate(neigh_all))
            _ks, c, _h, _ct, rep = reference_counts(nb_u, k, reference, cache_dir, "near_match:" + tset.hash(), True,
                                                    S.scan_chunk_bp, log=log, threads=S.threads or None)
            reports.append(rep)
            say(rep.line())
            present = nb_u[c > 0]
            n_ref = np.zeros(acc.size, np.int32)
            for j in range(k):
                for x in (1, 2, 3):
                    nb = core.canonical_int(K[acc] ^ core.U64(x << (2 * j)), k)
                    in_cat = K[np.minimum(np.searchsorted(K, nb), nM - 1)] == nb
                    if present.size:
                        n_ref += (present[np.minimum(np.searchsorted(present, nb), present.size - 1)] == nb) & ~in_cat
            markers["near_reference_outside_targets"] = 0
            markers.loc[acc, "near_reference_outside_targets"] = n_ref

    # ---- 7. tables
    resolv = pd.concat(res_frames, ignore_index=True) if res_frames else pd.DataFrame()
    sep_cols = ["level", "group_a", "group_b", "n_shared", "n_only_a", "n_only_b", "jaccard", "note"]
    sep = pd.concat(sep_frames, ignore_index=True)[sep_cols] if sep_frames else pd.DataFrame(columns=sep_cols)

    # per target: identical incidence columns, finest level resolved
    order = np.lexsort((inc_m, inc_t))
    tt = inc_t[order]
    bounds = np.r_[np.flatnonzero(np.r_[True, tt[1:] != tt[:-1]]), order.size]
    Ko, co = K[inc_m[order]], inc_c[order]
    col_hash = {}
    for a, b in zip(bounds[:-1].tolist(), bounds[1:].tolist()):
        col_hash[int(tt[a])] = core.sha256_bytes(Ko[a:b].tobytes(), co[a:b].tobytes())
    del Ko, co, order, tt
    by_hash = {}
    for ti, h in col_hash.items():
        if not t_ctrl[ti]:
            by_hash.setdefault(h, []).append(ti)
    inc_spec = {lv: np.bincount(inc_t[cols[f"specific@{lv}"][inc_m]], minlength=nT) for lv in levels}
    n_distinct = np.bincount(inc_t, minlength=nT)
    trows = []
    for ti, t in enumerate(T):
        if t_ctrl[ti]:
            continue
        r = dict(target_id=t.target_id, target_type=t.target_type, target_class=t.target_class, haplotype=t_hap_name[ti],
                 in_background=bool(in_bg_t[ti]), no_copy_matching=bool(t.no_copy_matching), length=len(t.sequence),
                 n_valid_windows=int(nwin[ti]),
                 n_distinct_kmers=int(n_distinct[ti]))
        fr = fs = ""
        for lv in levels:
            g = lvl_gid[lv][ti]
            gname = lvl_names[lv][g] if g >= 0 else ""
            r[f"group@{lv}"] = gname
            r[f"n_specific_carried@{lv}"] = int(inc_spec[lv][ti])
            st = lvl_status.get(lv, {}).get(gname, "")
            r[f"status@{lv}"] = st
            if st == "RESOLVED":
                fr = lv
            if st in ("RESOLVED", "FRAGILE"):
                fs = lv
        r["finest_level_resolved"] = fr
        r["finest_level_with_any_marker"] = fs
        same = by_hash.get(col_hash.get(ti, ""), [])
        r["indistinguishable_from"] = "|".join(ids[x] for x in same if x != ti) if len(same) <= 50 else f"{len(same) - 1} other copies"
        trows.append(r)
    tres = pd.DataFrame(trows)

    # exclusion impact per class (closure note 39 gate 4: representation before / after each mask)
    irows = []
    cm = np.unique(inc_m * cls_names.size + cls_id[inc_t])
    cm_m, cm_c = cm // cls_names.size, cm % cls_names.size
    sources = dict(excl_masks)
    if screened:
        sources["off_target"] = ~off_pass
        sources["competitor"] = ~comp_pass
    sources["quality_flag_rejected"] = rej_flag
    for ci, cname in enumerate(cls_names):
        mm = cm_m[cm_c == ci]
        row = dict(target_class=cname, n_candidate_kmers=int(mm.size))
        removed = np.zeros(mm.size, bool)
        for sname, mask in sources.items():
            row[f"removed_by:{sname}"] = int(mask[mm].sum())
            removed |= mask[mm]
        row["n_removed_any"] = int(removed.sum())
        row["n_kept"] = int((~removed).sum())
        irows.append(row)
    impact = pd.DataFrame(irows)

    def _fh(p):
        return core.sha256_file(p, memo_dir=cache_dir)
    excl_hashes = {**{n: _fh(p) for n, p in fa_named.items()}, **{n: _fh(p) for n, p in bed_named.items()}}
    bg_txt = background if isinstance(background, str) else list(background)
    panel_version = core.sha256_bytes("nkmer-panel-1", ref_sha or "no-reference", tset.hash(), k, json.dumps(excl_hashes, sort_keys=True),
                                      json.dumps(haplotypes or {}, sort_keys=True), json.dumps(bg_txt),
                                      json.dumps(S.as_dict(), sort_keys=True, default=str))[:20]
    manifest = dict(engine=ENGINE_VERSION, panel_version=panel_version, k=k, levels=list(levels), target_set_hash=tset.hash(),
                    n_targets=nT, n_context_intervals=len(context), n_candidate_kmers=int(nM),
                    reference=str(reference) if reference else None, reference_sha256=ref_sha,
                    approved_reference_sha256=approved_reference_sha256, haplotypes=haplotypes or {}, background=bg_txt,
                    contigs_without_haplotype=other_contigs[:20],
                    exclude_fasta=fa_named, exclude_bed=bed_named, exclusion_sha256=excl_hashes, extra_references=extra_named,
                    offtarget_categories=cat_named, context_labels=sorted({c.context_of for c in context if c.context_of}),
                    settings=S.as_dict(), cache=[r.as_dict() for r in reports], separation_skipped=sep_skipped,
                    status_counts={str(a): int(b) for a, b in zip(*np.unique(status.astype(str), return_counts=True))},
                    note="fixture or development run unless the caller records otherwise; no read was counted here")
    arrays = dict(occ_m=inv, occ_t=occ_t, occ_pos=occ_pos, inc_m=inc_m, inc_t=inc_t, inc_c=inc_c, inc_first=inc_first,
                  t_hap_name=t_hap_name)
    return Catalogue(k, tset, levels, markers, resolv, sep, tres, impact, manifest, reports, arrays)
