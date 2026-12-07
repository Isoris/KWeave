"""Result state of a dosage row, per fish x target (author, 7 Dec 2026: "if some cluster is missing ... it should be noted
also ... this is also a state"; decision KWeave-not-found-state). Written in lane WL70 (7 Dec 2026), part of the package
since the branch review-2026-12-08 (nkmer 0.4.0); the default caller is nkmer.report.result_report.

The state is a RESULT, separate from the gate states (PASS / FAIL_RULE / FAIL_NOT_TESTED):

  DOSAGE_ESTIMATED             the target's words are counted above the NEG- floor and the estimate is not low
  LOW_SIGNAL                   above the NEG- floor, but under `low_cut` units (absolute)
  LOW_RELATIVE_TO_COHORT       at or above `low_cut` units, but under `low_cut` x the cohort median of the target
                               (decision WL70-state-low-relative-label, 7 Dec 2026)
  NOT_FOUND                    negative evidence only: all of (a)-(d) hold; the row carries the dosage still compatible ("< x")
  NOT_FOUND_JUNCTION_SUPPORTED NOT_FOUND + positive evidence: words that span the joint of the two flanks of the missing
                               segment (junction_words) are counted at the fish's control dosage
  NOT_TESTABLE                 a word check or a sample check fails, or k-mer and depth disagree

Rule (every threshold is a Params field; defaults named here):
  word checks (b)   n testable words >= min_words (100); expected count of ONE unit, E_one = sum(q x D) / n_units,
                    >= min_expected_one_unit (30); NEG- floor in units < low_cut (0.25 = Settings.presence_cut), else the
                    floor cannot be told from a low dosage
  NEG- floor        the fish's own NEG- words (words not found in the reference): 99th percentile of the summed count of
                    n_words NEG- words (multinomial resampling of the NEG- count distribution, `neg_draws` draws, seed)
  at the floor (c)  observed summed count of the target words T <= that 99th percentile
  upper bound       one-sided 95 % Poisson upper bound of T, in units: n_units x UB95(T) / sum(q x D)  -> "< x"
  sample checks (a) control depth >= min_control_depth (5 = Settings.min_control_depth); the caller's checks (C03-C05, C14
                    of this fish) all pass; at least `min_other_ok` (5) of the OTHER reference targets within
                    [other_lo, other_hi] (0.5-2) x their cohort median
  depth (d)         where a depth estimate exists: depth <= low_cut units; without one the flag DEPTH_NOT_AVAILABLE is set
Order: word checks fail -> NOT_TESTABLE; above the floor and not low -> DOSAGE_ESTIMATED (sample flags are kept in the
row); else sample checks fail -> NOT_TESTABLE; above the floor -> LOW_SIGNAL; at the floor with depth above the cut ->
NOT_TESTABLE (KMER_AT_FLOOR_DEPTH_ABOVE_CUT); at the floor -> NOT_FOUND (or the junction tier).
Class-level note (same decision): a target whose cohort median is itself under `low_cut` units is low in the cohort as a
word class. Its rows above the NEG- floor get no per-fish LOW label: they stay DOSAGE_ESTIMATED with the flag
CLASS_COHORT_MEDIAN_BELOW_LOW_CUT, and class_notes() writes one row for the class. Rows at the floor keep the rule above.
Params(legacy_low_labels=True) gives the labels of the WL70 v2 tables (one LOW_SIGNAL label, no class-level note).
Words: "not found", never "absent"; a dosage estimate, not a copy number; no gain / loss is inferred.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import core
from .normalise import make_gc_model, HISTORICAL_MIN_PER_CLASS, HISTORICAL_TRIM_TOP
from .settings import PROPOSED_SETTINGS

STATES = ("DOSAGE_ESTIMATED", "LOW_RELATIVE_TO_COHORT", "LOW_SIGNAL", "NOT_FOUND", "NOT_FOUND_JUNCTION_SUPPORTED", "NOT_TESTABLE")
CLASS_LOW_FLAG = "CLASS_COHORT_MEDIAN_BELOW_LOW_CUT"


@dataclass
class Params:
    min_words: int = 100
    min_expected_one_unit: float = 30.0
    low_cut: float = PROPOSED_SETTINGS["presence_cut"][0]
    min_control_depth: float = PROPOSED_SETTINGS["min_control_depth"][0]
    neg_percentile: float = 99.0
    neg_draws: int = 2000
    upper_bound_level: float = 0.95
    other_lo: float = 0.5
    other_hi: float = 2.0
    min_other_ok: int = 5
    junction_min_dosage: float = 0.5      # junction words / control depth; 1 is expected when both homologues lack the segment
    junction_min_share_seen: float = 0.8
    junction_min_words: int = 10
    seed: int = 20261207
    legacy_low_labels: bool = False       # True: the labels of the WL70 v2 tables (LOW_SIGNAL also for rows low only relative
    #                                       to the cohort; no class-level note)


def poisson_upper(t, level=0.95):
    """One-sided upper bound of a Poisson mean given the count t (exact, chi-square form). t = 0 -> 3.0 at 95 %."""
    from scipy.stats import chi2
    return float(chi2.ppf(level, 2 * (float(t) + 1)) / 2)


def neg_floor(neg_counts, n_words, percentile=99.0, draws=2000, seed=20261207):
    """Percentile of the summed count of n_words words drawn (with replacement) from the fish's NEG- count distribution."""
    c = np.asarray(neg_counts, float)
    c = c[np.isfinite(c)]
    if not c.size or n_words <= 0:
        return np.nan
    vals, n = np.unique(c, return_counts=True)
    rng = np.random.default_rng(seed)
    return float(np.percentile(rng.multinomial(int(n_words), n / n.sum(), size=draws) @ vals, percentile))


def target_metrics(sample, words: pd.DataFrame, counts, control_gc, control_counts, neg_counts, units: dict, params: Params = None,
                   gc_model="class_trimmed_mean", sample_checks: dict = None, policy=""):
    """Stage 1, one fish: one row per word class with the counts behind the state. words: word_class, multiplicity,
    gc_count; counts aligned; control_* = one control set of the same fish; neg_counts = counts of the NEG- words;
    units = {word_class: (n units of the reference, unit name)}; sample_checks = {name: bool} from the caller."""
    P = params or Params()
    N = np.asarray(counts, float)
    cgc, cc = np.asarray(control_gc, np.int64), np.asarray(control_counts, float)
    model = make_gc_model(gc_model, trim_top=HISTORICAL_TRIM_TOP, min_per_class=HISTORICAL_MIN_PER_CLASS).fit(cgc, cc)
    D, _n, _b = model.depth(words.gc_count.to_numpy())
    mult = words.multiplicity.to_numpy(float)
    cls = words.word_class.to_numpy()
    negc = np.asarray(neg_counts, float)
    negc = negc[np.isfinite(negc)]
    checks = dict(sample_checks or {})
    rows = []
    for c in pd.unique(cls):
        ok = (cls == c) & np.isfinite(N) & np.isfinite(D) & (D > 0)
        n_units, unit = units.get(c, (1.0, c))
        n = int(ok.sum())
        T = float(N[ok].sum())
        E_ref = float((mult[ok] * D[ok]).sum())
        F = neg_floor(negc, n, P.neg_percentile, P.neg_draws, P.seed)
        to_units = (n_units / E_ref) if E_ref > 0 else np.nan
        rows.append(dict(sample=sample, target=c, policy=policy, unit=unit, n_units_reference=n_units, n_words_testable=n,
                         count_sum=T, expected_count_at_reference_dosage=E_ref, expected_count_one_unit=E_ref / n_units if n_units else np.nan,
                         dosage_estimate=T * to_units, share_words_seen=float((N[ok] > 0).mean()) if n else np.nan,
                         NEG_n_words=int(negc.size), NEG_share_words_seen=float((negc > 0).mean()) if negc.size else np.nan,
                         NEG_floor_count_p99=F, NEG_floor_dosage_p99=F * to_units,
                         dosage_upper_bound_95=poisson_upper(T, P.upper_bound_level) * to_units,
                         control_depth=float(model.global_depth), n_controls=int(model.n_controls),
                         sample_checks_caller=";".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in checks.items()),
                         sample_checks_caller_pass=all(checks.values()) if checks else True))
    return pd.DataFrame(rows)


def assign_states(metrics: pd.DataFrame, params: Params = None, reference_targets=None, depth: pd.DataFrame = None,
                  junction: pd.DataFrame = None, cohort_median: dict = None):
    """Stage 2, all fish: the state of every row. reference_targets: targets used for 'other targets estimated normally'
    (default: all). depth: sample, target, depth_estimate (same unit as the row). junction: sample, target,
    junction_n_words, junction_share_words_seen, junction_dosage (junction words / control depth). cohort_median:
    {target: median dosage}; default = the median over the fish of `metrics`."""
    P = params or Params()
    m = metrics.copy().reset_index(drop=True)
    med = dict(cohort_median) if cohort_median is not None else m.groupby("target").dosage_estimate.median().to_dict()
    m["cohort_median_dosage"] = m.target.map(med)
    m["dosage_over_cohort_median"] = m.dosage_estimate / m.cohort_median_dosage
    ref = set(reference_targets) if reference_targets is not None else set(m.target)
    r = m[m.target.isin(ref)]
    r_ok = r.dosage_over_cohort_median.between(P.other_lo, P.other_hi)
    n_ok = r_ok.groupby(r["sample"]).sum().to_dict()
    n_ref = r.groupby("sample").size().to_dict()
    self_ok = pd.Series(False, index=m.index)
    self_ok.loc[r.index] = r_ok
    m["n_other_reference_targets"] = [n_ref.get(s, 0) - (1 if t in ref else 0) for s, t in zip(m["sample"], m.target)]
    m["n_other_reference_targets_within_range"] = [int(n_ok.get(s, 0)) - int(self_ok[i]) for i, s in zip(m.index, m["sample"])]
    if depth is not None and len(depth):
        m = m.merge(depth[["sample", "target", "depth_estimate"]], on=["sample", "target"], how="left")
    else:
        m["depth_estimate"] = np.nan
    if junction is not None and len(junction):
        m = m.merge(junction[["sample", "target", "junction_n_words", "junction_share_words_seen", "junction_dosage"]], on=["sample", "target"], how="left")
    else:
        m["junction_n_words"], m["junction_share_words_seen"], m["junction_dosage"] = np.nan, np.nan, np.nan
    states, flags, texts = [], [], []
    for x in m.itertuples():
        f = []
        if x.n_words_testable < P.min_words:
            f.append(f"FEWER_THAN_{P.min_words}_TESTABLE_WORDS")
        if not (x.expected_count_one_unit >= P.min_expected_one_unit):
            f.append("EXPECTED_COUNT_OF_ONE_UNIT_TOO_SMALL")
        if not (x.NEG_floor_dosage_p99 < P.low_cut):
            f.append("NEG_FLOOR_NOT_BELOW_LOW_CUT")
        word_fail = bool(f)
        s = []
        if not (x.control_depth >= P.min_control_depth):
            s.append("CONTROL_DEPTH_BELOW_FLOOR")
        if not x.sample_checks_caller_pass:
            s.append("SAMPLE_CONTROL_FAILED")
        if x.n_other_reference_targets_within_range < min(P.min_other_ok, x.n_other_reference_targets):
            s.append("OTHER_TARGETS_NOT_IN_RANGE")
        at_floor = x.count_sum <= x.NEG_floor_count_p99
        low_abs = x.dosage_estimate < P.low_cut
        low = low_abs or (np.isfinite(x.dosage_over_cohort_median) and x.dosage_over_cohort_median < P.low_cut)
        class_low = (not P.legacy_low_labels) and np.isfinite(x.cohort_median_dosage) and x.cohort_median_dosage < P.low_cut
        has_depth = np.isfinite(x.depth_estimate)
        if class_low:
            f.append(CLASS_LOW_FLAG)
        if word_fail:
            st = "NOT_TESTABLE"
        elif not at_floor and (class_low or not low):
            st = "DOSAGE_ESTIMATED"
        elif s:
            st = "NOT_TESTABLE"
        elif not at_floor:
            st = "LOW_SIGNAL" if (low_abs or P.legacy_low_labels) else "LOW_RELATIVE_TO_COHORT"
        elif has_depth and x.depth_estimate > P.low_cut:
            st = "NOT_TESTABLE"
            f.append("KMER_AT_FLOOR_DEPTH_ABOVE_CUT")
        else:
            st = "NOT_FOUND"
            if not has_depth:
                f.append("DEPTH_NOT_AVAILABLE")
            if (np.isfinite(x.junction_dosage) and x.junction_n_words >= P.junction_min_words
                    and x.junction_dosage >= P.junction_min_dosage and x.junction_share_words_seen >= P.junction_min_share_seen):
                st = "NOT_FOUND_JUNCTION_SUPPORTED"
            elif np.isfinite(x.junction_dosage):
                f.append("JUNCTION_WORDS_COUNTED_NOT_AT_CONTROL_DOSAGE")
            else:
                f.append("JUNCTION_WORDS_NOT_COUNTED")
        states.append(st)
        flags.append(";".join(f + s))
        ub = f"< {x.dosage_upper_bound_95:.3g} {x.unit} equivalents"
        texts.append({"DOSAGE_ESTIMATED": f"dosage estimate {x.dosage_estimate:.3g} {x.unit} equivalents",
                      "LOW_SIGNAL": f"dosage estimate {x.dosage_estimate:.3g} {x.unit} equivalents, above the NEG- floor, low",
                      "LOW_RELATIVE_TO_COHORT": f"dosage estimate {x.dosage_estimate:.3g} {x.unit} equivalents, "
                                                f"{x.dosage_over_cohort_median:.2f} x the cohort median",
                      "NOT_FOUND": f"not found: dosage {ub} (words at the NEG- floor of this fish)",
                      "NOT_FOUND_JUNCTION_SUPPORTED": f"not found, junction supported: dosage {ub}; junction words at {x.junction_dosage:.2f} x control depth",
                      "NOT_TESTABLE": "not testable"}[st])
    m["result_state"], m["state_flags"], m["result_text"] = states, flags, texts
    return m


def class_notes(states: pd.DataFrame, params: Params = None, state_col="result_state"):
    """One row per target (word class): cohort size, cohort median, fish per state, and the class-level note for a target
    whose cohort median is under `low_cut` units ("low in the cohort as a word class": it describes the word class in this
    cohort, not single fish). Descriptive."""
    P = params or Params()
    rows = []
    for tgt, g in states.groupby("target", sort=False):
        med = float(g.cohort_median_dosage.iloc[0]) if "cohort_median_dosage" in g else float(g.dosage_estimate.median())
        low = bool(np.isfinite(med) and med < P.low_cut)
        d = dict(target=tgt, n_fish=len(g), cohort_median_dosage=med, class_low_in_cohort=low)
        for st in STATES:
            d[f"n_{st}"] = int((g[state_col] == st).sum())
        d["class_note"] = (f"cohort median {med:.3g} is under {P.low_cut:g} unit: the word class is low in this cohort; no per-fish "
                           f"LOW label and no default follow-up" if low else "")
        rows.append(d)
    return pd.DataFrame(rows)


def metrics_from_catalogue(cat, counts, sample="", levels=None, params: Params = None, settings=None, gc_matched=True,
                           ploidy_factor=1.0, sample_checks: dict = None, policy=""):
    """Stage 1 for the generic path (markers.discover -> dosage.count_reads): the rows of target_metrics() for every group
    of every level of a catalogue. target = '<level>:<group>'. Words = the counted markers specific to the group at that
    level; multiplicity = occurrences of the word in the targets; units = member copies of the group in the reference;
    D = the control depth of dosage._normalise (same controls as estimate_dosage); NEG- words = the markers of the targets
    of class NEGATIVE (none in the panel -> NEG_floor NaN -> the rows are NOT_TESTABLE with NEG_FLOOR_NOT_BELOW_LOW_CUT)."""
    from .dosage import _normalise
    from .settings import Settings
    from .targets import CONTROL_CLASS, NEGATIVE_CLASS
    P, S = params or Params(), settings or Settings()
    m = cat.markers
    N, _c, _gc, CD, D, _sup, _fb, _x, _ih, _h = _normalise(cat, counts, S, gc_matched, ploidy_factor, None)
    D = D * ploidy_factor
    occ = m.target_occurrences.to_numpy(float)
    neg = (m.target_class == NEGATIVE_CLASS).to_numpy() & np.isfinite(N)
    negc = N[neg]
    checks = dict(sample_checks or {})
    in_bg = dict(zip(cat.target_resolution.target_id, cat.target_resolution.in_background)) if len(cat.target_resolution) else {}
    finest = cat.levels[-1]
    rows = []
    for lv in (levels or cat.levels):
        members = {}
        for t in cat.carriers:
            if t.target_class in (CONTROL_CLASS, NEGATIVE_CLASS) or not in_bg.get(t.target_id, True):
                continue
            g = t.level(lv) or (t.target_id if lv == finest else "")
            if g:
                members.setdefault(g, []).append(t.target_id)
        spec, grp = m[f"specific@{lv}"].to_numpy(), m[f"group@{lv}"].to_numpy()
        for g, mem in members.items():
            ok = spec & (grp == g) & np.isfinite(N) & np.isfinite(D) & (D > 0)
            n, n_units = int(ok.sum()), float(len(mem))
            T = float(N[ok].sum())
            E_ref = float((occ[ok] * D[ok]).sum())
            F = neg_floor(negc, n, P.neg_percentile, P.neg_draws, P.seed)
            to_units = (n_units / E_ref) if E_ref > 0 else np.nan
            rows.append(dict(sample=sample, target=f"{lv}:{g}", level=lv, group=g, policy=policy, unit="assembled copy",
                             n_units_reference=n_units, n_words_testable=n, count_sum=T, expected_count_at_reference_dosage=E_ref,
                             expected_count_one_unit=E_ref / n_units if n_units else np.nan, dosage_estimate=T * to_units,
                             share_words_seen=float((N[ok] > 0).mean()) if n else np.nan, NEG_n_words=int(negc.size),
                             NEG_share_words_seen=float((negc > 0).mean()) if negc.size else np.nan, NEG_floor_count_p99=F,
                             NEG_floor_dosage_p99=F * to_units, dosage_upper_bound_95=poisson_upper(T, P.upper_bound_level) * to_units,
                             control_depth=float(CD.global_median), n_controls=int(CD.n_controls),
                             sample_checks_caller=";".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in checks.items()),
                             sample_checks_caller_pass=all(checks.values()) if checks else True))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ junction words
def junction_words(left_flank, right_flank, k=31, min_anchor=5, in_reference=None):
    """Words that span the joint left_flank|right_flank (the sequence a fish carries when the segment between the two
    flanks is missing). left_flank = sequence that ENDS at the left boundary, right_flank = sequence that STARTS at the
    right boundary (same strand). Every word holds at least min_anchor bases of each flank: k - 2 x min_anchor + 1 words
    at most. Words with a base other than A/C/G/T are left out. in_reference: callable(uint64 array) -> bool array;
    a word that also occurs in the reference is left out (it would be counted in a fish that carries the segment).
    Returns DataFrame kmer_int (canonical), left_bases, right_bases."""
    L, R = core.as_bytes(left_flank).upper(), core.as_bytes(right_flank).upper()
    if len(L) < k - min_anchor or len(R) < k - min_anchor:
        raise ValueError(f"each flank needs at least k - min_anchor = {k - min_anchor} bases")
    rows = []
    for a in range(min_anchor, k - min_anchor + 1):          # a = bases taken from the left flank
        w = L[len(L) - a:] + R[:k - a]
        if set(w) <= set(b"ACGT"):
            rows.append((w.decode(), a, k - a))
    d = pd.DataFrame(rows, columns=["kmer", "left_bases", "right_bases"])
    if not len(d):
        return d.assign(kmer_int=np.zeros(0, np.uint64))
    d["kmer_int"] = core.kmers_from_strings(d.kmer.tolist(), k)
    d = d.drop_duplicates("kmer_int").reset_index(drop=True)
    if in_reference is not None:
        d = d[~np.asarray(in_reference(d.kmer_int.to_numpy(np.uint64)), bool)].reset_index(drop=True)
    return d


def junction_words_from_reference(reference, fai, contig, segment_start0, segment_end, k=31, min_anchor=5, in_reference=None):
    """junction_words for the segment [segment_start0, segment_end) of a contig: flanks of k bases read from the assembly."""
    left = core.fetch(reference, fai, contig, max(0, segment_start0 - k), segment_start0)
    right = core.fetch(reference, fai, contig, segment_end, segment_end + k)
    d = junction_words(left, right, k, min_anchor, in_reference)
    d.insert(0, "segment", f"{contig}:{segment_start0}-{segment_end}")
    return d


def junction_row(sample, target, junction_counts, control_depth):
    """One row for assign_states(junction=...): junction words counted in the fish, as a share of the control depth."""
    c = np.asarray(junction_counts, float)
    return dict(sample=sample, target=target, junction_n_words=int(c.size), junction_share_words_seen=float((c > 0).mean()) if c.size else np.nan,
                junction_dosage=float(c.mean() / control_depth) if c.size and control_depth else np.nan)
