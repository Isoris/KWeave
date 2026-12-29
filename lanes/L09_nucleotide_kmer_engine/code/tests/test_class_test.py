"""measure class-state-test (29 Dec 2026): planted copies that follow the class, copies that only follow the family, exact P by hand, and what must be refused."""
import itertools
import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from kweave_measure import cli as MC, ports_classtest as K  # noqa: E402

N = 24                                                                     # 4 families of 6
IND = ["i%02d" % i for i in range(N)]
CLASS = {x: (0, 0, 1, 1, 2, 2)[i % 6] if i < 18 else 2 for i, x in enumerate(IND)}      # family f3 holds one class only
INV = [x for x in IND[:18] if CLASS[x] == 2]


def data(low, extra=5, share=None):
    """low: {copy: individuals with a low state}; `extra` copies that are found in everyone"""
    share, r = share or {}, np.random.default_rng(5)
    ids = list(low) + ["bg%d" % i for i in range(extra)]
    return dict(copies=[dict(copy_id=c, contig="c1", start0=1000 + 100 * i, end=1050 + 100 * i, readable="yes", group="single" if c.startswith("bg") else "family") for i, c in enumerate(ids)],
                regions=[dict(region="R", contig="c1", start0=1000, end=9000)], members=[dict(region="R", individual=x, **{"class": CLASS[x]}) for x in IND], families=[dict(individual=x, family="f%d" % (i // 6)) for i, x in enumerate(IND)],
                cells=[dict(copy_id=c, individual=x, share_found=.1 if x in low.get(c, ()) else share.get(c, {}).get(x, .9 + r.random() * .05), dosage=.1 if x in low.get(c, ()) else 1) for c in ids for x in IND])


def go(tmp, T, *more):
    for n, x in T.items():
        pd.DataFrame(x).to_csv(tmp / (n + ".tsv"), sep="\t", index=False)
    MC.main(["class-state-test"] + sum((["--" + n, str(tmp / (n + ".tsv"))] for n in T), []) + ["--permutations", "1999", "--out", str(tmp / "o")] + list(more))
    t, r, g = (pd.read_csv(tmp / "o" / n, sep="\t", comment="#", keep_default_na=False) for n in ("TESTS.tsv", "REGIONS.tsv", "GROUPS.tsv"))
    return t.set_index("copy_id"), r, g


def test_POS_a_copy_that_follows_the_class_and_one_that_follows_the_family(tmp_path):
    t, r, g = go(tmp_path, data(dict(follows=INV, family=IND[18:], both=IND[18:] + IND[:1])))
    f, a = t.loc["follows"], t.loc["family"]
    assert float(f.P_low) < .005 and float(f.q_low) < .05 and f.informative == "yes" and float(f.low_change_per_class) == pytest.approx(.5)
    assert (f.n_0, f.n_1, f.n_2, f.low_0, f.low_1, f.low_2) == (6, 6, 12, 0, 0, 6)
    assert (a.low_2, a.state_low, a.P_low) == (6, "not_tested_low_never_varies_in_a_family", "")          # 6 of 12 against 0 of 12 over all individuals, but only between families
    assert t.loc["bg0"].state_low == "not_tested_low_never_varies_in_a_family" and t.loc["bg0"].state_share == "tested"
    assert r.iloc[0].state == "tested" and (r.iloc[0].families, r.iloc[0].families_two_classes) == (4, 3)
    assert g[(g.value == "low") & (g.group == "family")].iloc[0][["copies", "tested", "q_below_fdr"]].tolist() == [3, 2, 1]
    assert set(g.value) == {"low", "share", "share_alone"}


def test_POS_low_only_in_a_family_with_one_class_is_told(tmp_path):
    t, *_ = go(tmp_path, data(dict(x=[IND[18]])))
    assert (t.loc["x"].informative, float(t.loc["x"].P_low), t.loc["x"].state_low) == ("no", 1.0, "tested")


def test_POS_P_equals_all_rearrangements():
    """two families of 4 with classes 0 0 1 1: 36 rearrangements, all counted"""
    fam, sc = np.repeat(["a", "b"], 4), np.array([0., 0, 1, 1] * 2)
    y = np.array([[0., 0, 1, 1, 0, 1, 1, 1], [1, 0, 0, 1, 0, 0, 0, 1]])
    yc = K.centre(y, fam)
    P = [[abs(yc[k] @ np.r_[p, q]) >= abs(yc[k] @ sc) - 1e-9 for p in set(itertools.permutations(sc[:4])) for q in set(itertools.permutations(sc[4:]))] for k in (0, 1)]
    assert [len(p) for p in P] == [36, 36]
    r = K.test(y, sc, fam, 40000, lambda m: np.random.default_rng(1))
    assert r["P"] == pytest.approx([np.mean(p) for p in P], abs=.01)


def test_POS_a_shift_of_the_whole_region_is_taken_out(tmp_path):
    """every copy has fewer found words in the inverted class: no copy stands out; one that falls further does"""
    sh = {c: {x: .8 - .2 * CLASS[x] / 2 for x in IND} for c in ["bg%d" % i for i in range(5)] + ["a"]}
    sh["b"] = {x: .8 - .5 * CLASS[x] / 2 for x in IND}
    t, *_ = go(tmp_path, data(dict(a=[], b=[]), share=sh))
    assert (t.loc["a"].state_share, t.loc["a"].P_share) == ("not_tested_share_never_varies_in_a_family", "") and float(t.loc["a"].P_share_alone) < .005 and float(t.loc["b"].P_share) < .005 and float(t.loc["b"].share_change_per_class) == pytest.approx(-.15)


def test_POS_an_unchanged_copy_shows_it_in_the_share_alone(tmp_path):
    """4 of 6 copies follow the class: the median moves, and the two unchanged ones get a small P_share"""
    r = np.random.default_rng(2)
    sh = {c: {x: .9 - .1 * CLASS[x] + r.normal(0, .005) for x in IND} for c in "abcd"}
    sh.update({c: {x: .9 + r.normal(0, .005) for x in IND} for c in ("bg0", "bg1")})
    t, *_ = go(tmp_path, data(dict(a=[], b=[], c=[], d=[]), extra=2, share=sh))
    assert float(t.loc["bg0"].P_share) < .005 and float(t.loc["bg0"].P_share_alone) > .05 and float(t.loc["a"].P_share_alone) < .005


def test_POS_the_scale_of_the_classes_changes_no_P():
    r = np.random.default_rng(4)
    fam, sc, y = np.repeat(list("abcd"), 6), r.integers(0, 3, 24).astype(float), (r.random((40, 24)) < .3).astype(float)
    P = [K.test(y, sc * f, fam, 999, lambda m: np.random.default_rng(1))["P"] for f in (1, 1e-11, 1e8)]
    assert np.array_equal(P[0], P[1], equal_nan=True) and np.array_equal(P[0], P[2], equal_nan=True)


def test_POS_what_was_left_out_is_counted_and_no_old_table_stays(tmp_path):
    T = data(dict(follows=INV), extra=6)
    T["regions"][0]["end"] = 1000 + 100 * 6 + 20                                          # cuts the last copy
    T["members"].append(dict(region="R", individual="nobody", **{"class": 1}))
    t, r, _ = go(tmp_path, T)
    assert "bg5" not in t.index and r.iloc[0][["copies_readable", "copies_over_the_border", "left_out_no_cell"]].tolist() == [6, 1, 1]
    t, r, g = go(tmp_path, T, "--min-copies", "50")
    assert (len(t), len(g), r.iloc[0].state) == (0, 0, "not_tested_fewer_than_50_copies")


def test_POS_classes_that_are_close_keep_their_own_columns(tmp_path):
    T = data(dict(follows=INV))
    for m in T["members"]:
        m["class"] = 1000000.1 + m["class"] / 10
    t, *_ = go(tmp_path, T)
    assert sum(t.loc["follows", c] for c in t.columns if c.startswith("n_")) == 24


def test_POS_missing_is_left_out_and_never_zero(tmp_path):
    T = data(dict(follows=INV))
    T["cells"] = [c for c in T["cells"] if not (c["copy_id"] == "follows" and c["individual"] in ("i00", "i04"))]
    t, *_ = go(tmp_path, T)
    f = t.loc["follows"]
    assert (f.individuals, f.n_0, f.n_2, f.low_2, t.loc["bg0"].individuals) == (22, 5, 11, 5, 24) and float(f.P_low) < .01
    T = data(dict(follows=INV))
    T["members"][0]["class"] = ""
    T["families"] = T["families"][:1] + T["families"][2:]
    _, r, _ = go(tmp_path, T)
    assert r.iloc[0][["individuals", "left_out_no_class", "left_out_no_family"]].tolist() == [22, 1, 1]


def test_POS_other_copies_and_the_row_order_change_no_P(tmp_path):
    low = dict(x=["i00", "i04", "i09", "i11"], y=INV[:3])
    a = go(tmp_path, data(low))[0]
    T = {k: pd.DataFrame(v).sample(frac=1, random_state=3).to_dict("records") for k, v in data(dict(low, z=INV)).items()}
    b = go(tmp_path, T)[0]
    assert (a.loc[["x", "y"], "P_low"].astype(float) == b.loc[["x", "y"], "P_low"].astype(float)).all()


def test_POS_region_holds_the_whole_copy_and_words_as_classes(tmp_path):
    T = data(dict(follows=INV), extra=6)
    T["regions"] = [dict(region="R", contig="c1", start0=1000, end=1550), dict(region="S", contig="c2", start0=0, end=9000)]          # R ends with bg4, before bg5
    T["members"] = [dict(region=r, individual=x, **{"class": "std mix inv".split()[CLASS[x]]}) for r in "RS" for x in IND]
    t, r, _ = go(tmp_path, T, "--scores", "std=0,mix=1,inv=2")
    assert "bg4" in t.index and "bg5" not in t.index and float(t.loc["follows"].P_low) < .005
    assert r.set_index("region").loc["S", "state"] == "not_tested_fewer_than_5_copies"


def test_POS_same_low_set(tmp_path):
    t, *_ = go(tmp_path, data(dict(a=INV, b=INV, c=INV[:2])))
    assert t.loc[["a", "b", "c", "bg0"], "same_low_set"].tolist() == [2, 2, 1, 0]


def test_NEG_random_low_states_pass_at_the_expected_rate():
    r = np.random.default_rng(8)
    fam, sc = np.repeat(np.arange(10).astype(str), 6), r.integers(0, 3, 60).astype(float)
    base = r.random(10)[np.repeat(np.arange(10), 6)]                         # families differ a lot
    y = (r.random((2000, 60)) < base).astype(float)
    p = K.test(y, sc, fam, 999, lambda m: np.random.default_rng(1))["P"]
    assert .03 < (p <= .05).mean() < .06


def test_NEG_correction():
    assert K.bh([.01, np.nan, .04, .03]) == pytest.approx([.03, np.nan, .04, .04], nan_ok=True)
    assert np.isnan(K.bh([np.nan])).all()


def test_NEG_refused(tmp_path):
    def bad(word, change, *more):
        T = data(dict(x=INV))
        change(T)
        with pytest.raises(SystemExit, match=word):
            go(tmp_path, T, *more)
    bad("occurs twice", lambda T: T["cells"].append(T["cells"][0]))
    bad("no number: give --scores", lambda T: T["members"][0].update({"class": "inv"}))
    bad("has no number", lambda T: None, "--scores", "0=0,1=1")
    bad("not in its table", lambda T: T["cells"].append(dict(copy_id="q", individual="i00", share_found=1, dosage=1)))
    bad("not in its table", lambda T: T["members"].append(dict(region="Q", individual="i00", **{"class": 1})))
    bad("between 0 and 1", lambda T: T["cells"][0].update(share_found=1.2))
    bad("end above start0", lambda T: T["copies"][0].update(end=1))
    for w in ("NA", "unknown", " "):
        bad("word for a missing value", lambda T: T["families"][0].update(family=w))
    bad("word for a missing value", lambda T: [x.update(region="none") for x in T["regions"] + T["members"]])
    bad("finite", lambda T: T["members"][0].update({"class": "inf"}))
    bad("every class once", lambda T: None, "--scores", "0=0,0=5,1=1,2=2")
    bad("permutations", lambda T: None, "--permutations", "10")
    bad("missing", lambda T: [x.pop("family") for x in T["families"]])
