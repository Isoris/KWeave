"""Unit dosage, region-resampling interval and state (the rule shared by lanes L37 / L128 / L130 / L134), vectorised.

A unit (copy, equivalence class, group) in a sample has a numerator and a denominator PER REGION:
    num[region] = sum over the unit's words in the region of read count / multiplicity (or count, with the multiplicity in den)
    den[region] = sum over the same words of the expected single-copy control depth
dosage = sum(num) / sum(den)   (1 = reference dosage on both homologues, 0.5 = on one)
interval = one region left out at a time, t limits (regions - 1), lower limit not below 0 (the REGION is the unit).
method="resample" is the earlier rule (2.5 / 97.5 % of the ratio over regions drawn with replacement): it holds the true dosage in
71 % of planted units with 3 regions and 92 % with 10; kept to reproduce stored tables and whenever `weights` are passed.
Phase 1.1 (verifier finding F3): every cell (unit x sample, or pseudo-copy) draws its OWN resamplings. One resampling
matrix shared by many cells couples their interval errors; it is used only when a caller passes `weights` explicitly.

States (cuts are parameters; defaults = the lane settings):
    not resolvable          n_regions < min_regions or dosage not finite
    insufficient coverage   only when min_expected_obs is given: 0.5 * sum(den) < min_expected_obs
    presence                lo > cut and dosage >= presence_point
    low                     lo > cut and dosage <  presence_point
    absent                  hi < cut and dosage < cut and (regions with ratio < cut) >= min_regions
    ambiguous               every other case
'absent' means: the reference words were not observed. It is not a deletion call.
"""
from __future__ import annotations

import hashlib
import warnings

import numpy as np
from scipy.stats import t as student

CUT = 0.25
PRESENCE_POINT = 0.75
MIN_REGIONS = 3
STATES = ("presence", "low", "absent", "ambiguous", "insufficient coverage", "not resolvable")


def state_of(r, lo, hi, n_low, n_reg, exp_half=None, min_expected_obs=None, cut=CUT, presence_point=PRESENCE_POINT,
             min_regions=MIN_REGIONS):
    """State of ONE unit in one sample (scalar version; the reference implementation of the rule)."""
    if n_reg < min_regions or not np.isfinite(r):
        return "not resolvable"
    if min_expected_obs is not None and exp_half is not None and exp_half < min_expected_obs:
        return "insufficient coverage"
    if lo > cut:
        return "presence" if r >= presence_point else "low"
    if hi < cut and r < cut and n_low >= min_regions:
        return "absent"
    return "ambiguous"


def states_vec(r, lo, hi, n_low, n_reg, exp_half=None, min_expected_obs=None, cut=CUT, presence_point=PRESENCE_POINT,
               min_regions=MIN_REGIONS):
    """Vectorised state_of: arrays of equal length (n_reg may be a scalar). Returns an object array of state names."""
    r = np.asarray(r, float)
    lo, hi, n_low = np.asarray(lo, float), np.asarray(hi, float), np.asarray(n_low)
    n_reg = np.broadcast_to(np.asarray(n_reg), r.shape)
    out = np.full(r.shape, "ambiguous", dtype=object)
    with np.errstate(invalid="ignore"):
        pres = lo > cut
        out[pres & (r >= presence_point)] = "presence"
        out[pres & (r < presence_point)] = "low"
        out[~pres & (hi < cut) & (r < cut) & (n_low >= min_regions)] = "absent"
    if min_expected_obs is not None and exp_half is not None:
        out[np.asarray(exp_half, float) < min_expected_obs] = "insufficient coverage"
    out[(n_reg < min_regions) | ~np.isfinite(r)] = "not resolvable"
    return out


def boot_weights(n_reg, nb, rng):
    """(nb, n_reg) matrix of resampling counts: row b = how many times each region is drawn in draw b
    (n_reg draws with replacement). Equivalent to index resampling; lets the ratio of sums be a matrix product."""
    idx = rng.integers(0, n_reg, (nb, n_reg))
    w = np.zeros((nb, n_reg), np.float64)
    np.add.at(w, (np.repeat(np.arange(nb), n_reg), idx.ravel()), 1.0)
    return w


def boot_per_cell(num, den, nb, rng, max_elements=3_000_000):
    """2.5 / 97.5 % of the resampled ratio of sums, with independent region resamplings for every cell.
    num, den: (cells, regions). Cells are processed in chunks of at most max_elements index entries."""
    n_cells, n_reg = num.shape
    lo, hi = np.full(n_cells, np.nan), np.full(n_cells, np.nan)
    step = max(1, int(max_elements // max(1, nb * n_reg)))
    for a in range(0, n_cells, step):
        c = min(step, n_cells - a)
        idx = rng.integers(0, n_reg, (c, nb, n_reg), dtype=np.int32)
        bn = np.take_along_axis(num[a:a + c, None, :], idx, axis=2).sum(2)
        bd = np.take_along_axis(den[a:a + c, None, :], idx, axis=2).sum(2)
        with np.errstate(invalid="ignore", divide="ignore"):
            b = bn / bd
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)      # all-NaN rows (no denominator) stay NaN
            lo[a:a + c], hi[a:a + c] = np.nanpercentile(b, [2.5, 97.5], axis=1)
    return lo, hi


def left_out(num, den):
    """95 % limits of sum(num) / sum(den) with one region left out at a time. num, den: (cells, regions). Regions without a
    denominator do not count; fewer than 2 with one: no interval."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    use = den > 0
    n = use.sum(1)
    sn, sd = np.where(use, num, 0).sum(1), np.where(use, den, 0).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = sn / sd
        part = (sn[:, None] - num) / (sd[:, None] - den)
        v = (n - 1) / n * np.where(use, (part - r[:, None]) ** 2, 0).sum(1)
        h = np.where(n >= 2, student.ppf(0.975, np.maximum(n - 1, 1)) * np.sqrt(v), np.nan)
    return np.maximum(r - h, 0), r + h


def cell_seed(base_seed, *key):
    """Seed of ONE cell (phase 1.3): [base_seed, h], h = first 8 bytes (big-endian) of sha256 of 'k1|k2|...'.
    Stable across runs, platforms and cell order; pass it to numpy.random.default_rng."""
    h = hashlib.sha256("|".join(str(x) for x in key).encode("utf-8")).digest()
    return [int(base_seed), int.from_bytes(h[:8], "big")]


def boot_keyed(num, den, nb, seeds):
    """2.5 / 97.5 % of the resampled ratio of sums; cell i draws from its own generator default_rng(seeds[i]).
    No cell's draws depend on another cell or on the order of the cells."""
    n_cells, n_reg = num.shape
    if len(seeds) != n_cells:
        raise ValueError("boot_keyed needs one seed per cell")
    lo, hi = np.full(n_cells, np.nan), np.full(n_cells, np.nan)
    for i in range(n_cells):
        idx = np.random.default_rng(seeds[i]).integers(0, n_reg, (nb, n_reg))
        with np.errstate(invalid="ignore", divide="ignore"):
            b = num[i][idx].sum(1) / den[i][idx].sum(1)
        if np.isfinite(b).any():
            lo[i], hi[i] = np.nanpercentile(b, [2.5, 97.5])
    return lo, hi


READING_NOT_RESOLVABLE = "no reading (not resolvable: fewer than 3 regions or no denominator)"


def state_reading(state, pattern):
    """Reading of a cell from its state and region pattern (frozen phase 1.3); empty only for presence."""
    if state == "presence":
        return ""
    if state == "not resolvable":
        return READING_NOT_RESOLVABLE
    if state == "insufficient coverage":
        return "coverage too low for a reading (insufficient coverage)"
    if pattern == "mixed_regions":
        return "reference words partly not observed (mixed regions)"
    if pattern == "uniform_absence":
        return f"reference words not observed (uniform absence; {state})"
    return f"reference words uniformly reduced ({state})"


def unit_estimate(num, den, rng=None, nb=1000, weights=None, min_expected_obs=None, cut=CUT,
                  presence_point=PRESENCE_POINT, min_regions=MIN_REGIONS, cell_seeds=None, method="left-out"):
    """num, den: (cells, regions). One row = one unit in one sample (or one simulated pseudo-copy).
    Returns dict of arrays over cells: dosage, lo, hi, n_low (regions with ratio < cut), n_mid, n_high
    (regions >= presence_point), exp_half (0.5 * sum den), state; and n_regions (scalar).
    method: left-out (default) | resample. nb, rng, cell_seeds and weights belong to resample only.
    weights: optional (nb, regions) resampling-count matrix (boot_weights) SHARED by all cells (tests, phase 1 behaviour);
    default: independent resamplings per cell drawn from rng (boot_per_cell).
    cell_seeds: optional list of one seed per cell (cell_seed); then every cell has its own generator (boot_keyed,
    phase 1.3) and rng / weights are not used."""
    num = np.atleast_2d(np.asarray(num, float))
    den = np.atleast_2d(np.asarray(den, float))
    num = np.where(den > 0, num, 0.0)                          # a region without an expected count is left out above the line too
    n_cells, n_reg = num.shape
    sd = den.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(sd > 0, num.sum(1) / np.where(sd > 0, sd, 1.0), np.nan)
        rr = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    n_low = np.nansum(rr < cut, axis=1) if n_reg else np.zeros(n_cells, int)
    n_high = np.nansum(rr >= presence_point, axis=1) if n_reg else np.zeros(n_cells, int)
    n_mid = (np.isfinite(rr).sum(1) - n_low - n_high) if n_reg else np.zeros(n_cells, int)
    if n_reg >= 2:
        if method == "left-out" and weights is None:
            lo, hi = left_out(num, den)
        elif cell_seeds is not None:
            lo, hi = boot_keyed(num, den, nb, cell_seeds)
        elif weights is None:
            if rng is None:
                raise ValueError("unit_estimate needs rng or weights for the region resampling")
            lo, hi = boot_per_cell(num, den, nb, rng)
        else:
            bn = num @ weights.T
            bd = den @ weights.T
            with np.errstate(invalid="ignore", divide="ignore"):
                b = bn / bd
            lo, hi = np.nanpercentile(b, [2.5, 97.5], axis=1)
    else:
        lo = hi = np.full(n_cells, np.nan)
    st = states_vec(r, lo, hi, n_low, n_reg, 0.5 * sd, min_expected_obs, cut, presence_point, min_regions)
    return dict(dosage=r, lo=lo, hi=hi, n_low=n_low, n_mid=n_mid, n_high=n_high, exp_half=0.5 * sd, state=st, n_regions=n_reg)


def region_pattern_class(n_low, n_mid, n_high, n_reg, uniform_share=0.90, mixed_share=0.10):
    """Region pattern of a unit that is NOT in state presence (frozen rule, KW02; names describe the pattern only):
        uniform_absence   no region >= presence_point and >= uniform_share of the regions < cut
        mixed_regions     regions < cut AND regions >= presence_point, each >= mixed_share of the regions (and >= 1)
        uniform_reduced   every other case
    Vectorised over cells. The interpretation limits are measured by the sensitivity grid, not assumed."""
    n_low, n_mid, n_high = (np.asarray(x, float) for x in (n_low, n_mid, n_high))
    n = np.maximum(np.asarray(n_reg, float), 1.0)
    out = np.full(n_low.shape, "uniform_reduced", dtype=object)
    out[(n_high == 0) & (n_low / n >= uniform_share)] = "uniform_absence"
    out[(n_high >= 1) & (n_low >= 1) & (n_high / n >= mixed_share) & (n_low / n >= mixed_share)] = "mixed_regions"
    return out
