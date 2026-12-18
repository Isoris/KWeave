"""KW01: marker multiplicity matrix, rank, conditioning, identifiable configurations, unresolved copies, equivalence classes.

Model. A locus has copy records c = 1..C. A marker word w occurs m[w, c] times in copy c (the multiplicity). With
d[c] the dosage of copy c in a sample (1 = both homologues), the expected count of w is
        E[x_w] = depth_w * sum_c m[w, c] * d[c].
Words with the same multiplicity vector carry the same information: they form one MARKER PATTERN (one row of the matrix).
What a library can estimate is the row space of the pattern matrix A (patterns x units):
    a unit u is identifiable        <=> e_u is orthogonal to the null space of A
    a group sum is identifiable     <=> 1_G is orthogonal to the null space of A
Nothing here reads a count: the analysis is reference-side.

Physical units = DISJOINT SEGMENTS (rule N1, phase 1.1; verifier finding F1). When the span of a record lies inside
the span of another record, the word occurrences inside the inner span are listed for both records, although they exist
once. Phase 1 merged the records into one unit; that is wrong when the nested records are themselves disjoint (their
words sit in different segments). Phase 1.1 keeps one unit per record and removes the double listing instead:
    segment of a record without nested records  = the whole record
    segment of a nested record                  = the whole nested record (minus records nested in it)
    segment of a container                      = the container REMAINDER: its occurrences minus those of the records
                                                  nested directly in it (multiplicity = m[container] - sum m[children])
A nested record is estimated from its own segment like any other unit. The container record is a COMPOSITE (remainder +
nested segments): it gets estimate_level COMPOSITE_CONTAINER; its remainder segment is reported under its own name.
Words whose summed copy incidence exceeds their number of occurrences in the locus after this step are counted and
reported (diagnostic N2), never silently used; a negative remainder multiplicity is set to 0 and counted.

Two class definitions are reported side by side (both frozen in the validation definitions before the benchmark):
    class_structural  connected components of the null-space projector: units that the eligible patterns cannot separate
                      even by subtraction.
    class_direct      conservative reporting class: a unit is DIRECT when a pattern confined to it alone has
                      >= min_regions regions. A unit that is not direct joins the units of the eligible shared pattern
                      with the smallest support that contains it (ties: more regions, then lexical order).
estimate_level per copy:
    COPY_DIRECT              own pattern with >= min_regions regions; no nested record
    COPY_BY_DIFFERENCE_ONLY  identifiable only by subtracting other units (no own pattern with enough regions); the
                             variance inflation is reported; not released as a copy-level estimate in phase 1
    GROUP_ONLY               estimable only as a member of a class (shared markers only, or algebraic)
    COMPOSITE_CONTAINER      a record that holds nested records: remainder segment + nested segments; the record-level
                             number is a composite, the remainder segment has its own columns
    NO_MARKER                no eligible pattern contains the unit
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

TOL_ID = 1e-8


@dataclass
class LocusMarkers:
    """Reference-side description of one marker library set of one locus.
    copies     ordered copy ids
    words      DataFrame, one row per word: columns region (label of the anchor region), outside (occurrences outside the
               copies of the locus that the library tolerates; 0 when none), locus_mult (occurrences inside the locus, NaN
               if unknown), eligible (bool: the word is used for estimates under the lane rule, e.g. contained in one block)
    inc        DataFrame, one row per (word, copy): columns word (row number in words), copy (index in copies), mult
    spans      {copy: (contig, start, end)} or {}"""
    locus: str
    k: int
    copies: list
    words: pd.DataFrame
    inc: pd.DataFrame
    spans: dict = field(default_factory=dict)
    source: str = ""


# ----------------------------------------------------------------------------------------------- physical units (N1)
def nesting(copies, spans):
    """{copy: outermost container} for records whose span lies inside another record's span (same contig).
    Identical spans: the record earlier in `copies` is the container. Records without a span are never nested."""
    order = {c: i for i, c in enumerate(copies)}
    parent = {}
    for a in copies:
        if a not in spans:
            continue
        ca, sa, ea = spans[a]
        best = None
        for b in copies:
            if b == a or b not in spans:
                continue
            cb, sb, eb = spans[b]
            if cb != ca or not (sb <= sa and ea <= eb):
                continue
            if (sb, eb) == (sa, ea) and order[b] > order[a]:
                continue
            if best is None or (spans[best][2] - spans[best][1], -order[best]) < (eb - sb, -order[b]):
                best = b
        if best is not None:
            parent[a] = best
    out = {}
    for a in parent:
        b, seen = parent[a], {a}
        while b in parent and b not in seen:
            seen.add(b)
            b = parent[b]
        out[a] = b
    return out


def direct_parent(copies, spans):
    """{record: the SMALLEST record whose span contains it} (same contig; identical spans: the record earlier in `copies`
    is the container, and of two containers with identical spans the later one is the inner one). The tree of nested
    records; a record without a span has no parent."""
    order = {c: i for i, c in enumerate(copies)}
    out = {}
    for a in copies:
        if a not in spans:
            continue
        ca, sa, ea = spans[a]
        best = None
        for b in copies:
            if b == a or b not in spans:
                continue
            cb, sb, eb = spans[b]
            if cb != ca or not (sb <= sa and ea <= eb):
                continue
            if (sb, eb) == (sa, ea) and order[b] > order[a]:
                continue
            if best is None or (eb - sb, -order[b]) < (spans[best][2] - spans[best][1], -order[best]):
                best = b
        if best is not None:
            out[a] = best
    return out


def segment_incidence(lm, parent):
    """Incidence at segment level: (inc DataFrame word / copy / mult with the remainder multiplicities, n_negative).
    mult_segment[w, c] = mult[w, c] - sum over the records nested directly in c of mult[w, child]; rows with 0 are dropped."""
    if not parent:
        return lm.inc[["word", "copy", "mult"]].copy(), 0
    cidx = {c: i for i, c in enumerate(lm.copies)}
    pidx = np.full(len(lm.copies), -1, np.int64)
    for ch, pa in parent.items():
        pidx[cidx[ch]] = cidx[pa]
    inc = lm.inc[["word", "copy", "mult"]].copy()
    sub = inc[pidx[inc["copy"].to_numpy()] >= 0].copy()
    sub["copy"] = pidx[sub["copy"].to_numpy()]
    sub["mult"] = -sub["mult"]
    seg = pd.concat([inc, sub], ignore_index=True).groupby(["word", "copy"], sort=True)["mult"].sum().reset_index()
    n_neg = int((seg.mult < 0).sum())
    seg = seg[seg.mult > 0].reset_index(drop=True)
    return seg, n_neg


def physical_units(copies, container_of):
    """unit index per copy and the unit names (= container copy id; a free-standing copy is its own unit)."""
    heads = [c for c in copies if c not in container_of]
    idx = {c: i for i, c in enumerate(heads)}
    unit_of = np.array([idx[container_of.get(c, c)] for c in copies], dtype=int)
    return unit_of, heads


# ----------------------------------------------------------------------------------------------- patterns
def build_patterns(lm: LocusMarkers, unit_of, n_units, seed=20261206):
    """Marker patterns at physical-unit level.
    Returns (patterns DataFrame, word_pattern array (-1 = word without incidence), diagnostics dict).
    patterns columns: pattern_id, units (tuple of unit indices), mults (tuple, aligned), n_units, n_words, n_words_eligible,
    n_regions (distinct anchor regions of the eligible words), has_outside, outside_occurrences."""
    inc = lm.inc
    nW = len(lm.words)
    u = unit_of[inc["copy"].to_numpy()]
    key = inc["word"].to_numpy().astype(np.int64) * n_units + u
    order = np.argsort(key, kind="stable")
    ks = key[order]
    ms = inc["mult"].to_numpy()[order].astype(np.int64)
    first = np.r_[True, ks[1:] != ks[:-1]]
    gid = np.cumsum(first) - 1
    mu = np.zeros(gid[-1] + 1 if gid.size else 0, np.int64)
    np.maximum.at(mu, gid, ms)                        # nested records share occurrences: unit multiplicity = max
    wu, uu = ks[first] // n_units, ks[first] % n_units
    # diagnostic N2: summed copy incidence above the number of locus occurrences
    tot_copy = np.bincount(inc["word"].to_numpy(), weights=inc["mult"].to_numpy(), minlength=nW)
    tot_unit = np.bincount(wu, weights=mu, minlength=nW)
    lmult = lm.words["locus_mult"].to_numpy(float) if "locus_mult" in lm.words else np.full(nW, np.nan)
    known = np.isfinite(lmult)
    diag = dict(n_words=nW, n_words_with_incidence=int((tot_copy > 0).sum()),
                n_words_copy_incidence_above_locus_occurrences=int((known & (tot_copy > lmult + 1e-9)).sum()),
                n_words_unit_incidence_above_locus_occurrences=int((known & (tot_unit > lmult + 1e-9)).sum()),
                n_words_unit_incidence_below_locus_occurrences=int((known & (tot_unit < lmult - 1e-9) & (tot_copy > 0)).sum()))
    # pattern hash per word: sum of independent 64-bit values of (unit, multiplicity)
    rng = np.random.default_rng(seed)
    maxm = int(mu.max()) if mu.size else 1
    rnd = rng.integers(1, 2 ** 63 - 1, size=(n_units, maxm + 1), dtype=np.int64).astype(np.uint64)
    h = np.zeros(nW, np.uint64)
    np.add.at(h, wu, rnd[uu, mu])
    outside = lm.words["outside"].to_numpy().astype(np.int64) if "outside" in lm.words else np.zeros(nW, np.int64)
    has_inc = tot_unit > 0
    h = h + (outside > 0).astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    uniq, inv = np.unique(h[has_inc], return_inverse=True)
    word_pattern = np.full(nW, -1, np.int64)
    word_pattern[has_inc] = inv
    # representative vector of each pattern + exact check of every word against it
    starts = np.r_[0, np.cumsum(np.bincount(wu, minlength=nW))]
    rep = {}
    widx = np.flatnonzero(has_inc)
    firstw = np.full(len(uniq), -1, np.int64)
    firstw[inv[::-1]] = widx[::-1]
    for p, w in enumerate(firstw):
        s, e = starts[w], starts[w + 1]
        rep[p] = (tuple(int(x) for x in uu[s:e]), tuple(int(x) for x in mu[s:e]))
    nuw = np.bincount(wu, minlength=nW)
    summ = np.bincount(wu, weights=mu, minlength=nW)
    exp_n = np.array([len(rep[p][0]) for p in range(len(uniq))])
    exp_s = np.array([sum(rep[p][1]) for p in range(len(uniq))])
    bad = int(((nuw[has_inc] != exp_n[inv]) | (summ[has_inc] != exp_s[inv])).sum())
    if bad:
        raise RuntimeError(f"pattern hash collision or inconsistent incidence in {bad} words")
    elig = lm.words["eligible"].to_numpy(bool) if "eligible" in lm.words else np.ones(nW, bool)
    if "eligible_single" in lm.words:      # a word confined to ONE unit follows the lane rule for copy-specific words
        elig = np.where(nuw == 1, lm.words["eligible_single"].to_numpy(bool), elig)
    reg = lm.words["region"].to_numpy()
    rows = []
    wp = pd.DataFrame(dict(p=word_pattern, e=elig, r=reg, o=outside))
    wp = wp[wp.p >= 0]
    g = wp.groupby("p")
    n_words = g.size()
    n_el = g.e.sum()
    n_reg = wp[wp.e].groupby("p").r.nunique()
    n_out = g.o.sum()
    for p in range(len(uniq)):
        us, ms_ = rep[p]
        rows.append(dict(pattern_id=p, units=us, mults=ms_, n_units=len(us), n_words=int(n_words.get(p, 0)),
                         n_words_eligible=int(n_el.get(p, 0)), n_regions=int(n_reg.get(p, 0)),
                         has_outside=bool(n_out.get(p, 0) > 0), outside_occurrences=int(n_out.get(p, 0))))
    # regions of the words confined to ONE unit (union over that unit's own patterns): the lane rule counts these
    single = np.array([rep[p][0][0] if len(rep[p][0]) == 1 else -1 for p in range(len(uniq))], dtype=np.int64)
    m = (word_pattern >= 0) & elig & (outside == 0)
    m[m] &= single[word_pattern[m]] >= 0
    own = np.zeros(n_units, np.int64)
    if m.any():
        o = pd.DataFrame(dict(u=single[word_pattern[m]], r=reg[m])).groupby("u").r.nunique()
        own[o.index.to_numpy()] = o.to_numpy()
    diag["own_regions"] = own
    return pd.DataFrame(rows), word_pattern, diag


def design_matrix(patterns, n_units, min_regions=3, scope="all_locus_confined"):
    """Eligible patterns of one configuration -> (A (patterns x units), region weights, pattern ids).
    scope: 'copy_specific_only' (patterns confined to one unit) or 'all_locus_confined' (every pattern without an
    occurrence outside the locus). Patterns with an outside occurrence are never in the matrix."""
    sel = (patterns.n_regions >= min_regions) & ~patterns.has_outside
    if scope == "copy_specific_only":
        sel &= patterns.n_units == 1
    elif scope != "all_locus_confined":
        raise ValueError(scope)
    P = patterns[sel]
    A = np.zeros((len(P), n_units))
    for i, r in enumerate(P.itertuples()):
        A[i, list(r.units)] = r.mults
    return A, P.n_regions.to_numpy(float), P.pattern_id.to_numpy()


def analyse(A, w):
    """Rank, singular values, condition numbers, null-space projector, identifiable units, structural components,
    covariance factor of the region-weighted least-squares solution."""
    n_units = A.shape[1]
    if A.shape[0] == 0:
        Pn = np.eye(n_units)
        return dict(rank=0, cond_unweighted=np.nan, cond_weighted=np.nan, P_null=Pn, identifiable=np.zeros(n_units, bool),
                    comp=np.arange(n_units), cov_diag=np.full(n_units, np.nan), sv=np.array([]))
    U_, s, Vt = np.linalg.svd(A, full_matrices=True)
    tol = max(A.shape) * np.finfo(float).eps * (s[0] if s.size else 0.0)
    rank = int((s > tol).sum())
    N = Vt[rank:].T
    Pn = N @ N.T
    ident = np.diag(Pn) < TOL_ID
    Aw = A * np.sqrt(w)[:, None]
    sw = np.linalg.svd(Aw, compute_uv=False)
    tolw = max(A.shape) * np.finfo(float).eps * (sw[0] if sw.size else 0.0)
    swp = sw[sw > tolw]
    cov = np.linalg.pinv(Aw.T @ Aw, hermitian=True)
    cov_diag = np.where(ident, np.diag(cov), np.nan)
    # components of the support of the null-space projector
    parent = list(range(n_units))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    ii, jj = np.nonzero(np.abs(Pn) > TOL_ID)
    for a, b in zip(ii, jj):
        if a < b:
            parent[find(a)] = find(b)
    comp = np.array([find(x) for x in range(n_units)])
    return dict(rank=rank, cond_unweighted=float(s[0] / s[rank - 1]) if rank else np.nan,
                cond_weighted=float(swp[0] / swp[-1]) if swp.size else np.nan, P_null=Pn, identifiable=ident, comp=comp,
                cov_diag=cov_diag, sv=s)


def direct_classes(patterns, n_units, min_regions=3, scope="all_locus_confined", own_regions=None):
    """class_direct (see module text). Returns (direct mask, own regions per unit, class id per unit, reason per unit,
    joining pattern id per unit or -1)."""
    el = patterns[(patterns.n_regions >= min_regions) & ~patterns.has_outside]
    own = np.zeros(n_units, int)
    if own_regions is not None:
        own = np.asarray(own_regions, int).copy()
    else:
        for r in patterns[(patterns.n_units == 1) & ~patterns.has_outside].itertuples():
            own[r.units[0]] = max(own[r.units[0]], r.n_regions)
    direct = own >= min_regions
    parent = list(range(n_units))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    reason = np.array([""] * n_units, dtype=object)
    joined = np.full(n_units, -1, int)
    shared = el[el.n_units >= 2] if scope == "all_locus_confined" else el.iloc[0:0]
    for u in np.flatnonzero(~direct):
        cand = [(r.n_units, -r.n_regions, r.units, r.pattern_id) for r in shared.itertuples() if u in r.units]
        if not cand:
            reason[u] = "NO_MARKER"
            continue
        cand.sort()
        _, _, units, pid = cand[0]
        joined[u] = pid
        for v in units:
            parent[find(v)] = find(u)
    cls = np.array([find(x) for x in range(n_units)])
    sizes = np.bincount(cls, minlength=n_units)
    for u in range(n_units):
        if sizes[cls[u]] > 1:
            reason[u] = "SHARED_MARKERS_ONLY"
    return direct, own, cls, reason, joined


CONFIGS = [("all_locus_confined", 3), ("all_locus_confined", 1), ("copy_specific_only", 3), ("copy_specific_only", 1)]
PRIMARY_CONFIG = ("all_locus_confined", 3)


def resolve(lm: LocusMarkers, configs=CONFIGS):
    """Full KW01 analysis of one locus library set.
    Returns dict(patterns, summary, classes, word_pattern, unit_names, unit_of, diag, matrices={config: (A, w, ids)})."""
    cont = direct_parent(lm.copies, lm.spans)
    children = {}
    for ch, pa in cont.items():
        children.setdefault(pa, []).append(ch)
    seg_inc, n_neg = segment_incidence(lm, cont)
    lm_seg = LocusMarkers(lm.locus, lm.k, lm.copies, lm.words, seg_inc, lm.spans, lm.source)
    nU = len(lm.copies)
    unit_of = np.arange(nU)
    unit_names = [c + "[remainder]" if c in children else c for c in lm.copies]
    patterns, word_pattern, diag = build_patterns(lm_seg, unit_of, nU)
    diag["n_word_segment_multiplicities_negative_set_to_0"] = n_neg
    members = {u: [lm.copies[u]] for u in range(nU)}
    summary, classes, mats = [], [], {}
    for scope, mr in configs:
        A, w, ids = design_matrix(patterns, nU, mr, scope)
        an = analyse(A, w)
        direct, own, dcls, dreason, joined = direct_classes(patterns, nU, mr, scope, diag["own_regions"])
        mats[(scope, mr)] = (A, w, ids)
        zero_col = (A != 0).sum(0) == 0 if A.shape[0] else np.ones(nU, bool)
        comp = an["comp"]
        comp_sizes = np.bincount(comp, minlength=nU)
        # is the plain sum of a structural component identifiable?
        sum_ident = {}
        for cidx in np.unique(comp):
            g = (comp == cidx).astype(float)
            sum_ident[cidx] = bool(np.linalg.norm(an["P_null"] @ g) < 1e-6) and not zero_col[comp == cidx].all()
        dsizes = np.bincount(dcls, minlength=nU)
        n_copy_direct = n_bydiff = n_group = n_nomark = n_comp = 0
        for ci, c in enumerate(lm.copies):
            u = unit_of[ci]
            is_container = c in children
            if is_container:
                rem = ("remainder segment direct (own regions %d)" % own[u]) if direct[u] else "remainder segment not direct"
                level, why = "COMPOSITE_CONTAINER", "record = remainder segment + nested segments " + "+".join(children[c]) + "; " + rem
            elif zero_col[u] and dreason[u] == "NO_MARKER":
                level, why = "NO_MARKER", "no eligible pattern contains the unit"
            elif direct[u]:
                level, why = "COPY_DIRECT", ""
            elif an["identifiable"][u]:
                level, why = "COPY_BY_DIFFERENCE_ONLY", "identifiable by subtraction of other units only"
            elif dsizes[dcls[u]] > 1 or comp_sizes[comp[u]] > 1:
                level, why = "GROUP_ONLY", "SHARED_MARKERS_ONLY" if dsizes[dcls[u]] > 1 else "ALGEBRAIC"
            else:
                level, why = "NO_MARKER", "no eligible pattern contains the unit"
            n_copy_direct += level == "COPY_DIRECT"
            n_bydiff += level == "COPY_BY_DIFFERENCE_ONLY"
            n_group += level == "GROUP_ONLY"
            n_nomark += level == "NO_MARKER"
            n_comp += level == "COMPOSITE_CONTAINER"
            d_members = sorted({m for v in np.flatnonzero(dcls == dcls[u]) for m in members[v]}, key=lm.copies.index)
            s_members = sorted({m for v in np.flatnonzero(comp == comp[u]) for m in members[v]}, key=lm.copies.index)
            eq_reg = (1.0 / an["cov_diag"][u]) if (an["identifiable"][u] and an["cov_diag"][u] > 0) else np.nan
            classes.append(dict(
                locus=lm.locus, k=lm.k, scope=scope, min_regions=mr, copy_order=ci + 1, copy=c,
                physical_unit=unit_names[u], nested_in=cont.get(c, ""), n_records_in_physical_unit=len(members[u]),
                segment_type=("container remainder" if is_container else "nested segment" if c in cont else "whole record"),
                nested_records="+".join(children.get(c, [])),
                own_pattern_regions=int(own[u]), direct=bool(direct[u]), algebraically_identifiable=bool(an["identifiable"][u]),
                equivalent_regions_weighted_least_squares=round(float(eq_reg), 3) if np.isfinite(eq_reg) else np.nan,
                variance_inflation_vs_own_regions=(round(float(own[u] / eq_reg), 4) if (np.isfinite(eq_reg) and own[u] > 0 and eq_reg > 0) else np.nan),
                class_direct="+".join(d_members), class_direct_size=len(d_members),
                class_structural="+".join(s_members), class_structural_size=len(s_members),
                class_structural_sum_identifiable=sum_ident[comp[u]] if comp_sizes[comp[u]] > 1 else np.nan,
                joining_pattern_id=int(joined[u]), estimate_level=level, class_reason=why))
        summary.append(dict(
            locus=lm.locus, k=lm.k, scope=scope, min_regions=mr, n_copies=len(lm.copies), n_physical_units=nU,
            n_nested_records=len(cont), n_patterns_total=len(patterns), n_patterns_eligible=int(A.shape[0]),
            n_patterns_with_outside_occurrence_excluded=int(patterns.has_outside.sum()), rank=an["rank"],
            rank_deficiency=nU - an["rank"], condition_number_unweighted=round(an["cond_unweighted"], 4) if np.isfinite(an["cond_unweighted"]) else np.nan,
            condition_number_region_weighted=round(an["cond_weighted"], 4) if np.isfinite(an["cond_weighted"]) else np.nan,
            n_units_algebraically_identifiable=int(an["identifiable"].sum()), n_copies_COPY_DIRECT=int(n_copy_direct),
            n_copies_COPY_BY_DIFFERENCE_ONLY=int(n_bydiff), n_copies_GROUP_ONLY=int(n_group), n_copies_NO_MARKER=int(n_nomark),
            n_copies_COMPOSITE_CONTAINER=int(n_comp),
            n_classes_direct_size_ge2=int(len({cl["class_direct"] for cl in classes[-len(lm.copies):] if cl["class_direct_size"] > 1})),
            n_classes_structural_size_ge2=int(len({cl["class_structural"] for cl in classes[-len(lm.copies):] if cl["class_structural_size"] > 1})),
            **{f"diag_{k_}": v for k_, v in diag.items() if k_ != "own_regions"}))
    pt = patterns.copy()
    pt.insert(0, "locus", lm.locus)
    pt.insert(1, "k", lm.k)
    pt["unit_names"] = pt.units.map(lambda t: ";".join(unit_names[i] for i in t))
    pt["multiplicities"] = [";".join(f"{unit_names[i]}:{m}" for i, m in zip(us, ms)) for us, ms in zip(pt.units, pt.mults)]
    pt["tier"] = np.where(pt.has_outside, "locus + outside occurrence", np.where(pt.n_units == 1, "unit-specific", "shared within locus"))
    for scope, mr in configs:
        ids = set(mats[(scope, mr)][2].tolist())
        pt[f"eligible__{scope}__min{mr}"] = pt.pattern_id.isin(ids)
    return dict(patterns=pt, summary=pd.DataFrame(summary), classes=pd.DataFrame(classes), word_pattern=word_pattern,
                unit_names=unit_names, unit_of=unit_of, diag=diag, matrices=mats, container_of=cont, children=children,
                segment_inc=seg_inc)


def leave_copy_out(patterns, unit_names, min_regions=3, own_regions=None):
    """C15 on the pattern matrix (reference side): each unit in turn is treated as MISSING from the reference.
    Every shared pattern {missing, others} would then be read as confined to the others. Per missing unit and affected
    unit: regions of patterns that become (falsely) specific to the affected unit, its own regions, and the share of its
    apparent own-marker regions that carry the missing unit's dosage as well (= cross-detection share).
    Also per missing unit: whether any eligible marker of another unit would still detect it (shared regions total)."""
    P = patterns[~patterns.has_outside]
    own = {}
    for r in P[P.n_units == 1].itertuples():
        own[r.units[0]] = own.get(r.units[0], 0) + r.n_regions
    if own_regions is not None:
        own = {u: int(n) for u, n in enumerate(own_regions)}
    rows = []
    for u, name in enumerate(unit_names):
        tot_shared = 0
        aff = {}
        for r in P[P.n_units >= 2].itertuples():
            if u not in r.units:
                continue
            tot_shared += r.n_regions
            rest = tuple(x for x in r.units if x != u)
            if len(rest) == 1:
                aff[rest[0]] = aff.get(rest[0], 0) + r.n_regions
        if not aff:
            rows.append(dict(missing_unit=name, affected_unit="", regions_becoming_specific_to_affected=0, own_regions_of_affected=np.nan,
                             cross_detection_share=0.0, regions_shared_by_missing_unit_total=tot_shared,
                             missing_unit_own_regions=own.get(u, 0), affected_resolvable_after=np.nan))
        for v, n in sorted(aff.items()):
            o = own.get(v, 0)
            rows.append(dict(missing_unit=name, affected_unit=unit_names[v], regions_becoming_specific_to_affected=n,
                             own_regions_of_affected=o, cross_detection_share=round(n / (n + o), 6) if (n + o) else np.nan,
                             regions_shared_by_missing_unit_total=tot_shared, missing_unit_own_regions=own.get(u, 0),
                             affected_resolvable_after=bool(n + o >= min_regions)))
    return pd.DataFrame(rows)


def leave_set_out(patterns, unit_names, sets, own_regions):
    """C16 / C17 on the pattern matrix: a SET of units (a group, a lineage) is treated as missing from the reference.
    sets = {name: iterable of unit indices}. Per set and affected remaining unit: regions of shared patterns that would be
    read as confined to that unit, and the cross-detection share; per set also the regions shared with >= 2 remaining units
    (patterns that stay shared but lose members) and the regions confined to the set (not detectable by the rest)."""
    P = patterns[~patterns.has_outside]
    rows = []
    for name, S in sets.items():
        S = set(int(x) for x in S)
        aff, still_shared, confined = {}, 0, 0
        for r in P.itertuples():
            us = set(r.units)
            if not (us & S):
                continue
            rest = us - S
            if not rest:
                confined += r.n_regions
            elif len(rest) == 1:
                v = next(iter(rest))
                aff[v] = aff.get(v, 0) + r.n_regions
            else:
                still_shared += r.n_regions
        base = dict(left_out_set=name, n_units_left_out=len(S), units_left_out=";".join(unit_names[u] for u in sorted(S)),
                    regions_confined_to_the_set=confined, regions_shared_with_2_or_more_remaining_units=still_shared)
        if not aff:
            rows.append(dict(base, affected_unit="", regions_becoming_specific_to_affected=0, own_regions_of_affected=np.nan, cross_detection_share=0.0))
        for v, n in sorted(aff.items()):
            o = int(own_regions[v])
            rows.append(dict(base, affected_unit=unit_names[v], regions_becoming_specific_to_affected=n, own_regions_of_affected=o,
                             cross_detection_share=round(n / (n + o), 6) if (n + o) else np.nan))
    return pd.DataFrame(rows)
