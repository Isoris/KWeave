"""measure variable-copies (28 Dec 2026): planted copies with known answers, controls through the same signs."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from kweave_measure import cli as MC, variability as V  # noqa: E402


def R(p):
    n = sum(1 for _ in __import__("itertools").takewhile(lambda x: x.startswith("#"), open(p, encoding="utf-8")))      # comment lines stand on top only
    return pd.read_csv(p, sep="\t", skiprows=n, keep_default_na=False, na_values=[""])


def plant(tmp, n_ctl=60, seed=3):
    """10 families of 4. two: families 0-2 lack the copy; scat: one sample of every family lacks it; grad: family level
    0.6 / 1.0 / 1.4; one: a single sample at 5; flat*: noise like the controls; mute: not readable; hole: a third of the samples missing."""
    rng = np.random.default_rng(seed)
    S, fam = [f"s{i}" for i in range(40)], [f"F{i // 4}" for i in range(40)]
    f = np.repeat(np.arange(10), 4)
    X = {f"c{i}": np.ones(40) for i in range(n_ctl)}
    X.update({f"flat{i}": np.ones(40) for i in range(30)})
    X["two"] = np.where(f < 3, 0.0, 1.0)
    X["scat"] = np.where(np.arange(40) % 4 == 0, 0.0, 1.0)
    X["grad"] = np.array([0.6, 1.0, 1.4])[f % 3]
    X["one"] = np.where(np.arange(40) == 7, 5.0, 1.0)
    X["mute"] = X["two"].copy()
    X["hole"] = X["two"].copy()
    D = pd.DataFrame({k: np.maximum(0, v + rng.normal(0, 0.06, 40)) for k, v in X.items()}, index=S).T
    D.loc["hole", S[:14]] = np.nan
    T = pd.DataFrame(dict(target=D.index, readable=[int(t != "mute") for t in D.index], single_copy_control=[int(t[0] == "c") for t in D.index], words=200,
                          cluster=["K1" if t in ("two", "scat", "flat0") else "K2" if t in ("mute", "hole") else "" for t in D.index]))
    D.index.name = "target"
    p = {k: str(tmp / k) for k in ("t", "d", "g", "out")}
    T.to_csv(p["t"], sep="\t", index=False)
    D.reset_index().to_csv(p["d"], sep="\t", index=False)
    pd.DataFrame(dict(sample=S, family=fam)).to_csv(p["g"], sep="\t", index=False)
    return p, D


def run(p, *more, groups=True):
    MC.main(["variable-copies", "--targets", p["t"], "--dosage", p["d"], "--out", p["out"], "--permutations", "500"] + ([] if "--long" in more else ["--wide"]) + (["--groups", p["g"]] if groups else []) + [m for m in more if m != "--long"])
    return R(os.path.join(p["out"], "COPIES_RANKED.tsv")).set_index("target")


def test_planted_copies_get_their_grade(tmp_path):
    p, _ = plant(tmp_path)
    r = run(p)
    g = r.grade.str[0]
    assert (g["two"], g["scat"], g["grad"]) == ("1", "2", "3")
    assert g["one"] == "5"                                                   # one extreme sample is no polymorphism
    assert r["rank"]["two"] == 1
    assert (r.n_low["two"], r.n_high["two"]) == (12, 28)
    assert (g[[f"flat{i}" for i in range(30)]] == "5").sum() >= 27
    for t, why in (("mute", "target not readable"), ("hole", "too many samples without a dosage")):
        assert r.grade[t] == "not assessable" and r.reason[t] == why
    c = R(os.path.join(p["out"], "CLUSTERS_RANKED.tsv")).set_index("cluster")
    assert (c.copies_two_states["K1"], c.copies_two_states_following_families["K1"], c.state["K1"]) == (2, 1, "ASSESSED")
    assert c.state["K2"] == "NOT_ASSESSABLE" and pd.isna(c.excess_sd_max["K2"])
    b = R(os.path.join(p["out"], "CONTROL_BACKGROUND.tsv")).set_index("sign")
    assert b.controls_with_sign["two states"] == 0 and b.controls["two states"] == 60
    m = R(os.path.join(p["out"], "TWO_STATE_COPIES_BY_SAMPLE.tsv")).set_index("target")
    assert sorted(m.index) == ["scat", "two"] and (m.loc["two", ["s0", "s39"]] == ["low", "present"]).all()


def test_long_table_gives_the_same_answer_and_families_are_optional(tmp_path):
    p, D = plant(tmp_path)
    a = run(p)
    D.reset_index().melt("target", var_name="sample", value_name="dosage").to_csv(p["d"], sep="\t", index=False)
    b = run(dict(p, out=str(tmp_path / "o2")), "--long")
    assert (a.grade.sort_index() == b.grade.sort_index()).all()
    c = run(dict(p, out=str(tmp_path / "o3")), "--long", groups=False)
    assert c.grade["two"][0] == "2" and c.P_family.isna().all()             # not tested is not 'follows families'


@pytest.mark.parametrize("case", ["negative", "few_controls", "twice", "unknown", "family_missing"])
def test_refusals(tmp_path, case):
    p, D = plant(tmp_path, n_ctl=30 if case == "few_controls" else 60)
    if case == "negative":
        D.iloc[0, 0] = -1
    if case == "unknown":
        D = D.rename(index={"two": "nobody"})
    if case == "twice":
        D = pd.concat([D, D.loc[["two"]]])
    D.index.name = "target"
    D.reset_index().to_csv(p["d"], sep="\t", index=False)
    if case == "family_missing":
        pd.read_csv(p["g"], sep="\t").iloc[1:].to_csv(p["g"], sep="\t", index=False)
    with pytest.raises(SystemExit) as e:
        run(p)
    assert e.value.code not in (0, None)


def test_noise_only_stays_quiet():
    rng = np.random.default_rng(1)
    D = 1 + rng.normal(0, 0.06, (400, 40))
    fam = [f"F{i // 4}" for i in range(40)]
    P = V.families(D, fam, None, rng, 400)[1]
    assert 0.02 < (P <= 0.05).mean() < 0.09
    ctl = np.arange(400) < 200
    e = V.excess(D, np.full(400, 100.0), ctl, np.ones(400, bool))
    assert (e["P"][~ctl] <= 0.05).mean() < 0.12
    assert (V.bh(e["P"][~ctl]) <= 0.05).sum() == 0


# ---------------------------------------------------------------- faults found by the independent check of 28 Dec 2026
def bigger(tmp, X, block=None, n_ctl=60, seed=5, **col):
    """60 samples, 15 families of 4; X {target: dosages}; controls like plant()"""
    rng = np.random.default_rng(seed)
    S = [f"s{i}" for i in range(60)]
    D = {f"c{i}": np.maximum(0, 1 + rng.normal(0, 0.1, 60)) for i in range(n_ctl)}
    D.update(X)
    D = pd.DataFrame(D, index=S).T
    D.index.name = "target"
    T = pd.DataFrame(dict(target=D.index, readable=1, single_copy_control=[int(t[0] == "c") for t in D.index], words=200)).assign(**{k: [f(t) for t in D.index] for k, f in col.items()})
    p = {k: str(tmp / k) for k in ("t", "d", "g", "out")}
    T.to_csv(p["t"], sep="\t", index=False)
    D.reset_index().to_csv(p["d"], sep="\t", index=False)
    g = pd.DataFrame(dict(sample=S, family=[f"F{i // 4}" for i in range(60)]))
    (g if block is None else g.assign(block=block)).to_csv(p["g"], sep="\t", index=False)
    return p


def test_continuous_noise_has_no_two_states(tmp_path):
    rng = np.random.default_rng(8)
    X = {f"u{i}": rng.uniform(0, 1.2, 60) for i in range(15)}
    X.update({f"n{i}": np.maximum(0, rng.normal(.5, .25, 60)) for i in range(15)})
    X.update({f"g{i}": rng.gamma(2, .4, 60) for i in range(10)})
    X.update({f"p{i}": np.maximum(0, rng.binomial(2, .6, 60) / 2 + rng.normal(0, .08, 60)) for i in range(15)})      # copy on two, one or no chromosome
    r = run(bigger(tmp_path, X))
    two = r.grade.str[0].isin(["1", "2"])
    noise = [t for t in r.index if t[0] in "ung"]
    assert (r.low_and_present[noise] == "yes").mean() > .9 and two[noise].sum() <= 1
    assert two[[f"p{i}" for i in range(15)]].sum() >= 14
    assert (r.separate_levels[[f"p{i}" for i in range(15)]].astype(float) == 3).sum() >= 12


def test_the_grade_uses_the_test_inside_the_blocks(tmp_path):
    rng = np.random.default_rng(9)
    b = np.repeat([0, 1, 2], 20)
    X = {f"b{i}": np.maximum(0, np.where(b == i % 3, .05, 1) + rng.normal(0, .06, 60)) for i in range(12)}              # differs between blocks, not between families of a block
    X.update({f"f{i}": np.maximum(0, np.where((np.arange(60) // 4) % 3 == i % 3, .05, 1) + rng.normal(0, .06, 60)) for i in range(6)})
    r = run(bigger(tmp_path, X, block=[f"B{i}" for i in b]))
    g = r.grade.str[0]
    assert (r.P_family[[f"b{i}" for i in range(12)]] < .01).all() and (g[[f"b{i}" for i in range(12)]] == "2").sum() >= 11
    assert (g[[f"f{i}" for i in range(6)]] == "1").all()


def test_controls_that_follow_families_raise_the_bar(tmp_path):
    rng = np.random.default_rng(10)
    fam = np.repeat(rng.normal(0, .12, 15), 4)                                    # one preparation effect per family, in every target
    X = {f"t{i}": 1 + fam + rng.normal(0, .1, 60) for i in range(40)}
    X.update({f"c{i}": 1 + fam + rng.normal(0, .1, 60) for i in range(60)})
    r = run(bigger(tmp_path, X))
    t = r.loc[[f"t{i}" for i in range(40)]]
    assert (t.q_family <= .05).mean() > .8 and t.grade.str[0].isin(["1", "3"]).mean() < .2
    b = R(os.path.join(tmp_path, "out", "CONTROL_BACKGROUND.tsv")).set_index("sign")
    assert b.share_controls["family P under the same limit"] > .8


def test_a_missing_copy_does_not_lower_the_sum(tmp_path):
    X = {f"k{i}": np.ones(60) for i in range(6)}
    X["k0"][3] = np.nan
    run(bigger(tmp_path, X, cluster=lambda t: "K" if t[0] == "k" else ""))
    c = R(os.path.join(tmp_path, "out", "CLUSTERS_RANKED.tsv")).iloc[0]
    assert (c.samples_summed, c.summed_dosage_min, c.summed_dosage_max) == (59, 6, 6)


def test_controls_and_targets_are_scaled_alike():
    rng = np.random.default_rng(11)
    lev = rng.uniform(.8, 1.6, 400)
    D = lev[:, None] * (1 + rng.normal(0, .1, (400, 60)))                          # noise grows with the level, controls and targets alike
    ctl = np.arange(400) < 200
    P = V.excess(D, np.full(400, 100.0), ctl, np.ones(400, bool))["P"][~ctl]
    assert abs((P <= .5).mean() - .5) < .12


def test_reading_of_the_tables(tmp_path):
    X = {"a": np.ones(60), "b": np.ones(60)}
    p = bigger(tmp_path, X, description=lambda t: "protein #3 like")
    t = pd.read_csv(p["t"], sep="\t", dtype=str)
    t.assign(readable="1.0", single_copy_control=t.single_copy_control + ".0").to_csv(p["t"], sep="\t", index=False)
    r = run(p)
    assert (r.grade == "control").sum() == 60 and (r.description == "protein #3 like").all() and "not assessable" not in set(r.grade)
    t.assign(readable="maybe").to_csv(p["t"], sep="\t", index=False)
    with pytest.raises(SystemExit, match="1 or 0 expected"):
        run(p)
    t.to_csv(p["t"], sep="\t", index=False)
    d = open(p["d"]).read().split("\n")
    for add in ("words", "s1"):                                                    # a column of --targets is no sample; a sample cannot come twice
        with open(p["d"], "w") as fh:
            fh.write("\n".join([d[0] + "\t" + add] + [x + "\t1" for x in d[1:] if x]) + "\n")
        with pytest.raises(SystemExit):
            run(p, groups=False)
