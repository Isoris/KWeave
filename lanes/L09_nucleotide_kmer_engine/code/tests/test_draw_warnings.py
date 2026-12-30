"""Too few random draws for one test alone to pass: the warning is printed and stands in the header of every table; no P changes."""
import itertools
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import test_class_test as CT  # noqa: E402
import test_ms25_cohort as CO  # noqa: E402
import test_ms25_measure as MM  # noqa: E402
import test_variable_copies as VC  # noqa: E402
import test_wl174_lowcall as LC  # noqa: E402
from kweave_measure import cli as MC, runrecord  # noqa: E402
from kweave_measure.variability import orderings  # noqa: E402


def low_call(tmp, few):
    t, w, c, g = LC.plant(tmp, n_real=8, ns=12)
    return ["low-call", "--targets", t, "--words", w, "--control-words", c, "--groups", g, "--min-class", "100", "--draws", "500", "--null-draws", "19" if few else "99", "--permutations", "39" if few else "79",
            "--colow-draws", "19" if few else "39", "--control-pairs", "5"], "LOW_CALLS.tsv", ["P_region", "P_word", "P_count", "P_dosage"]


def variable(tmp, few):
    p, _ = VC.plant(tmp, n_ctl=60)
    return ["variable-copies", "--targets", p["t"], "--dosage", p["d"], "--wide", "--groups", p["g"], "--permutations", "200" if few else "999"], "COPIES_RANKED.tsv", ["P_excess", "P_family"]


def class_state(tmp, few):
    T = CT.data(dict(follows=CT.INV, both=CT.IND[18:] + CT.IND[:1]))
    for n, x in T.items():
        pd.DataFrame(x).to_csv(tmp / (n + ".tsv"), sep="\t", index=False)
    return ["class-state-test"] + sum((["--" + n, str(tmp / (n + ".tsv"))] for n in T), []) + ["--permutations", "99" if few else "999"], "TESTS.tsv", ["P_low", "P_share", "P_share_alone"]


def containment(tmp, few):
    a = MM._rel(tmp)
    return [str(x) for x in a[:-1]] + ["15" if few else "200"], "RELATIONSHIPS_containment.tsv", ["share_null_ge_observed", "null_mean", "P"]


def cohort(tmp, few):
    return ["cohort-audit", "--estimates", CO._audit_table(tmp), "--primary", "Q0", "--boot", "5", "--sims", "9" if few else "19"], "MIXTURE_NEG_POS_calibration.tsv", ["p_parametric"]


# sums of the P values with few draws, of the version without the warning
CASES = [(low_call, [0.95, 2.1, 13.25, 12.7], ["region pattern, q_region and q_word: WARNING: too few random draws (19)", "inheritance, smaller of P_count and P_dosage", "COLOWNESS"]),
         (variable, [44.5245901639, 47.736318408], ["q_excess (each single-copy control is one draw): WARNING: too few random draws (60)", "q_family: WARNING: too few random draws (200)"]),
         (class_state, [0.66, 3.15, 2.71], ["q_share: WARNING: too few random draws (99)"]),
         (containment, [0.0666666667, 0.8365740741, 2 / 16], ["containment, P: WARNING"]), (cohort, [0.2], ["p_parametric of the NEG- cells: WARNING: too few random draws (9)"])]


@pytest.mark.parametrize("case, stored, texts", CASES, ids=[c[0].__name__ for c in CASES])
def test_warning_with_few_draws_only_and_the_same_P(case, stored, texts, tmp_path, capsys):
    for few in (True, False):
        a, table, cols = case(tmp_path, few)
        out = tmp_path / ("few" if few else "enough")
        MC.main(a + ["--out", str(out)])
        text, err = open(out / table, encoding="utf-8").read(), capsys.readouterr().err
        head = "".join(x + "\n" for x in text.split("\n") if x.startswith("#"))
        for t in texts:
            here = few or t.startswith("q_excess")                   # 60 single-copy controls are too few for 34 copies whatever the permutations
            assert (t in head) == here and (t in err) == here, (t, few)
        if few:
            v = pd.read_csv(out / table, sep="\t", comment="#")[cols].sum()
            assert v.tolist() == pytest.approx(stored, abs=1e-6)
        elif case is not variable:
            assert "WARNING" not in head


def test_number_of_orderings_by_hand():
    assert orderings("aabb") == len(set(itertools.permutations("aabb"))) and orderings("aabbab", [1, 1, 1, 1, 2, 2]) == 6 * 2 and orderings([]) == 1


def test_no_test_and_huge_numbers_never_stop_a_run(tmp_path):
    r = runrecord.Run("x", str(tmp_path), {}, {}, "")
    assert r.warn_draws(0, 5) == r.warn_draws(99, 0) == r.warn_draws([], 3) == "" and r.extra == []
    assert "too few random draws (99)" in r.warn_draws(99, 30, distinct=math.factorial(500)) and len(r.extra) == 1
    assert "only 6 different arrangements" in r.warn_draws(9999, 30, distinct=6)
