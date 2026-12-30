"""Interval of the word dosage: one region left out at a time, against a calculation by hand and against a planted truth."""
import numpy as np
from scipy.stats import t
from kweave_measure import estimate as E
from kweave_measure import cohortaudit as CA


def test_by_hand_and_same_in_both_commands():
    num, den = np.array([1.0, 2.0, 6.0]), np.array([2.0, 2.0, 4.0])
    part = [8 / 6, 7 / 6, 3 / 4]
    h = t.ppf(0.975, 2) * np.sqrt(2 / 3 * sum((p - 9 / 8) ** 2 for p in part))
    lo, hi = E.left_out(num[None], den[None])
    assert np.isclose(hi[0], 9 / 8 + h) and lo[0] == max(0, 9 / 8 - h)
    r, a, b, _ = CA.unit_stats(np.append(num, 5.0), np.append(den, 0.0), None)          # a region without a denominator does not count
    assert np.isclose(r, 9 / 8) and np.isclose((a, b), (lo[0], hi[0])).all()
    e = E.unit_estimate(np.append(num, 5.0)[None], np.append(den, 0.0)[None])            # the same in `estimate`: its reads do not count above the line either
    assert np.isclose(e["dosage"][0], 9 / 8) and np.isclose((e["lo"][0], e["hi"][0]), (lo[0], hi[0])).all()


def test_POS_holds_the_planted_dosage_where_resampling_does_not():
    g = np.random.default_rng(1)
    for n in (3, 5, 10):
        den = g.uniform(5, 15, (3000, n))
        num = den * g.normal(0.5, 0.12, (3000, n))
        lo, hi = E.left_out(num, den)
        assert 0.93 <= ((lo <= 0.5) & (0.5 <= hi)).mean() <= 0.97
        a, b = E.boot_per_cell(num, den, 200, g)
        assert ((a <= 0.5) & (0.5 <= b)).mean() < 0.92


def test_NEG_absent_words_stay_absent_and_one_region_has_no_interval():
    e = E.unit_estimate(np.zeros((1, 4)), np.ones((1, 4)))
    assert e["state"][0] == "absent" and e["lo"][0] == e["hi"][0] == 0
    assert np.isnan(E.left_out(np.array([[1.0, 0.0]]), np.array([[1.0, 0.0]]))[0][0])
