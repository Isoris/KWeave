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
    return pd.read_csv(p, sep="\t", comment="#", keep_default_na=False, na_values=[""])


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
