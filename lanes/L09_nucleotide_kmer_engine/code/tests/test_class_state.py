"""measure class-state-page (29 Dec 2026): planted states by class with known counts, and what the page must refuse."""
import copy
import json
import os
import sys

import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from kweave_measure import cli as MC  # noqa: E402

# region R1: i0-i3 class a, i4-i7 class b; region R2: i0-i5 class b, i6 class a, i7 has no class
IND = ["i%d" % i for i in range(8)]
T = dict(
    copies=[dict(copy_id=c, cluster=k, contig=g, start0=s, end=s + 500, region=r, label=c.upper(), id="X:" + c, family="fam " + k, listed=l, readable="yes", q=q) for c, k, g, s, r, l, q in
            (("c1", "K1", "chr1", 2000, "R1", "yes", .01), ("c2", "K1", "chr1", 4000, "R1", "yes", ""), ("o1", "K1", "chr1", 3000, "R1", "no", ""), ("o2", "K1", "chr1", 90000, "R1", "no", ""), ("c3", "K2", "chr2", 500, "R2", "yes", .0004))],
    regions=[dict(region="R1", contig="chr1", start0=1000, end=9000, contig_length=100000, text="A1"), dict(region="R2", contig="chr2", start0=0, end=5000, contig_length=5000, text="A2")],
    members=[dict(region="R1", individual=i, **{"class": "a" if n < 4 else "b"}) for n, i in enumerate(IND)] + [dict(region="R2", individual=i, **{"class": "a" if n == 6 else "b"}) for n, i in enumerate(IND[:7])],
    # c1: low in all of a, in none of b. c2: one low (i4), one unclear (i5), i0 not measured. c3: low only in i7, which has no class
    cells=[dict(copy_id="c1", individual=i, share_found=.1 if n < 4 else .9, dosage=.1 if n < 4 else 1) for n, i in enumerate(IND)]
    + [dict(copy_id="c2", individual=i, share_found=.19 if n in (4, 5) else .2, dosage=.34 if n == 4 else .35 if n == 5 else .1) for n, i in enumerate(IND) if n]
    + [dict(copy_id="c3", individual=i, share_found=.1 if n == 7 else .9, dosage=.1 if n == 7 else 1) for n, i in enumerate(IND)],
    cov=[dict(row=r, column=c, units=u, copies=u * 3, part=p, whole=u * 3, sum=p * 10) for r, c, u, p in (("r1", "k1", 5, 0), ("r1", "k2", 7, 4), ("r2", "k1", 0, 0), ("r2", "k2", 1, 1))])
SPEC = dict(classes=[dict(key="a", text="class a", colour="#d98a1e"), dict(key="b", text="class b", colour="#2a9d8f")], copies="copies.tsv", regions="regions.tsv", members="members.tsv", cells="cells.tsv",
            coverage=dict(table="cov.tsv", unit_word="units", rows=[dict(key="r1", text="row one", mark=True), dict(key="r2", text="row two")], columns=[dict(key="k1", text="one", colour="#8fbfe3"), dict(key="k2", text="two", colour="#1f4e8c", counted=True)], counted_text="counted"))


def go(tmp, spec=None, **tables):
    for n, x in dict(T, **tables).items():
        pd.DataFrame(x).to_csv(tmp / (n + ".tsv"), sep="\t", index=False)
    with open(tmp / "s.json", "w") as fh:
        json.dump(spec or SPEC, fh)
    MC.main(["class-state-page", "--spec", str(tmp / "s.json"), "--dpi", "60", "--out", str(tmp / "page")])
    return {t: pd.read_csv(tmp / f"page_{t}.tsv", sep="\t") for t in ("VALUES", "CELLS", "CLASSES") if os.path.exists(tmp / f"page_{t}.tsv")}


def test_POS_counts_by_class(tmp_path, capsys):
    r = go(tmp_path)
    n = {(x.copy_id, x[2]): (x.low, x.measured, x.not_measured) for x in r["CLASSES"].itertuples()}
    assert n == {("c1", "a"): (4, 4, 0), ("c1", "b"): (0, 4, 0), ("c2", "a"): (0, 3, 1), ("c2", "b"): (1, 4, 0), ("c3", "a"): (0, 1, 0), ("c3", "b"): (0, 6, 0)}
    s = {(x.copy_id, x.individual): x.state for x in r["CELLS"].itertuples()}
    assert (s["c2", "i0"], s["c2", "i1"], s["c2", "i4"], s["c2", "i5"]) == ("not measured", "found", "low", "unclear")
    assert ("c3", "i7") not in s                                                        # no class in that region: not drawn, but told
    v = r["VALUES"].set_index(["item", "quantity"]).value
    assert v["all copies", "low most often in one class"] == "class a 1; class b 1"      # c3 is low in no class
    assert v["row one", "counted"] == "7/12"
    assert v["row two | one", "units"] == "0"
    assert not [i for i in r["VALUES"]["item"] if i == "o2"]                              # a copy outside the region is not on its map
    t = capsys.readouterr().out
    assert "1 cells of individuals without a class not used" in t and "text problems 0" in t


def test_NEG_equal_shares_name_no_class(tmp_path):
    c = [dict(copy_id=k, individual=i, share_found=.1, dosage=.1) for k in ("c1", "c2", "c3") for i in IND]
    v = go(tmp_path, dict({k: x for k, x in SPEC.items() if k != "coverage"}), cells=c)["VALUES"].set_index("quantity").value
    assert pd.isna(v["low most often in one class"])


def test_POS_one_panel_alone_and_given_states(tmp_path, capsys):
    assert set(go(tmp_path, dict(coverage=SPEC["coverage"]))) == {"VALUES"}
    st = [dict(c, state="found" if c["copy_id"] == "c1" else "low") for c in T["cells"]]
    r = go(tmp_path, dict({k: x for k, x in SPEC.items() if k != "coverage"}), cells=st)
    assert set(r["CELLS"].state[r["CELLS"].copy_id == "c1"]) == {"found"}
    assert r["CLASSES"].set_index(["copy_id", "class"]).low["c3", "b"] == 6
    assert capsys.readouterr().out.count("text problems 0") == 2


def test_many_individuals_fit(tmp_path, capsys):
    ind = ["n%d" % i for i in range(240)]
    go(tmp_path, dict({k: x for k, x in SPEC.items() if k != "coverage"}), members=[dict(region=r, individual=i, **{"class": "ab"[n % 2]}) for r in ("R1", "R2") for n, i in enumerate(ind)],
       cells=[dict(copy_id=c, individual=i, share_found=.5, dosage=1) for c in ("c1", "c2", "c3") for i in ind])
    assert "text problems 0" in capsys.readouterr().out


def change(t, i, **k):
    x = copy.deepcopy(T[t])
    x[i].update(k)
    return {t: x}


@pytest.mark.parametrize("tables, spec, word", [
    (change("copies", 0, contig="chr2"), {}, "another contig"), (change("copies", 0, start0=20000, end=20500), {}, "outside its region"), (change("copies", 0, region="R9"), {}, "not in regions"),
    (change("copies", 1, copy_id="c1"), {}, "occurs twice"), (change("copies", 0, q=1.2), {}, "above 1"), (change("members", 0, **{"class": "z"}), {}, "not in the spec"), (change("members", 1, individual="i0"), {}, "occurs twice"),
    (change("cells", 0, share_found=1.2), {}, "above 1"), (change("regions", 1, end=6000), {}, "behind its contig"), (dict(cov=T["cov"][:3]), {}, "write 0"), (change("cov", 1, part=99), {}, "above whole"), (change("cov", 1, units=2.5), {}, "whole numbers"),
    ({}, dict(classes=SPEC["classes"][:1]), "2 to 4 classes"), ({}, dict(min_found=0), "min_found"), ({}, dict(copies=None, coverage=None), "neither"), ({}, dict(cells="no.tsv"), "not there")])
def test_refused(tmp_path, tables, spec, word):
    with pytest.raises(SystemExit) as e:
        go(tmp_path, dict(SPEC, **spec), **tables)
    assert word in str(e.value)
