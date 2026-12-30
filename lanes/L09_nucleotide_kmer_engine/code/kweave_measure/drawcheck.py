"""Can one real effect pass at all with this number of random draws?

A P value from random draws is never below floor = c / (draws + 1): c = 1 for one direction or for distances |x|, c = 2 when P is twice
the smaller tail. With Benjamini-Hochberg over m tests, one test alone passes only at P <= alpha / m. If the floor is above that, no single
test can pass, however strong its effect: k tests must be at the floor together, k = floor x m / alpha, rounded up. "Nothing significant" then
does not show that there is no effect. A design with few distinct arrangements (small groups) has a floor of its own that more draws do not lower.

This file is the same in every tool of the suite; it uses the standard library only and changes no P value.
"""
import math
import sys

EPS = 1e-9


def check(draws, tests, alpha=0.05, tail_count=1, distinct=None, corrected=True):
    """draws: draws per test, a number or one per test (the smallest counts, and the text says so); tests: number of tests corrected together;
    tail_count: 1 or 2, see above; distinct: number of distinct arrangements, if known (a number); corrected: False = every test at alpha.
    -> dict; state: 'enough', 'too_few_draws', 'too_few_arrangements' or 'not_applicable' (no test or no draw)"""
    many = sorted({int(d) for d in draws}) if hasattr(draws, "__iter__") else [int(draws)]
    tests = int(tests)
    if tests < 1 or not many or many[0] < 1:
        return dict(state="not_applicable", text="")
    if not 0 < alpha < 1 or tail_count not in (1, 2):
        raise ValueError("alpha must lie between 0 and 1, tail_count must be 1 or 2")
    n, m = many[0], tests if corrected else 1
    from_draws = min(1.0, tail_count / (n + 1.0))
    from_design = min(1.0, tail_count / float(distinct)) if distinct else 0.0
    floor, limit = max(from_draws, from_design), alpha / m
    together = max(1, math.ceil(floor / limit - EPS))
    need = max(1, math.ceil(tail_count / limit - EPS) - 1)
    d = dict(draws=n, tests=tests, alpha=alpha, smallest_P_possible=floor, P_needed_by_one_test_alone=limit, tests_needed_together=together, draws_needed=need)
    if floor <= limit * (1 + EPS):
        return dict(d, state="enough", text="")
    design = from_design > limit * (1 + EPS)
    few = "as few as {:,}".format(n) if len(many) > 1 else "{:,}".format(n)
    what = ("the groups allow only {:,} different arrangements".format(int(distinct)) if design else "too few random draws ({})".format(few))
    t = "WARNING: {}. The smallest possible P is {:.2g}; ".format(what, floor)
    if m > 1:
        t += "one of {:,} tests alone needs P <= {:.2g} to pass {:g} after correction. ".format(m, limit, alpha)
        t += ("At least {:,} tests must reach the smallest P together. ".format(together) if together <= m else "No test can pass. ")
    else:
        t += "no test can pass {:g}. ".format(alpha)
    t += "'Nothing significant' does not show here that there is no effect. This concerns tests at or near the smallest P; a test with a large P is not changed by more draws. "
    t += "More draws do not help: larger groups or fewer tests do." if design else "Use at least {:,} draws.".format(need)
    return dict(d, state="too_few_arrangements" if design else "too_few_draws", text=t)


def warn(draws, tests, alpha=0.05, tail_count=1, distinct=None, corrected=True, what="", out=None):
    """check, print the warning if there is one (standard error, or the function out) and give its text ('' = enough draws)"""
    t = check(draws, tests, alpha, tail_count, distinct, corrected)["text"]
    if t and what:
        t = "{}: {}".format(what, t)
    if t:
        out(t) if out else print(t, file=sys.stderr)
    return t
