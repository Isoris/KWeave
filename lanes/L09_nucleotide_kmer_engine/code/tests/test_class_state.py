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


# ---- faults found by the independent check of 29 Dec 2026
def only(**k):
    return dict({a: b for a, b in SPEC.items() if a != "coverage"}, **k)


def cover(**k):
    return dict(coverage=dict(SPEC["coverage"], **k))


@pytest.mark.parametrize("spec, word", [(only(low_dosage=float("nan")), "not a number"), (only(low_dosage="x"), "not a number"), (only(min_found=float("inf")), "not a number"), (only(classes=["a", "b"]), "no list of entries"),
                                        (only(classes=[dict(SPEC["classes"][0]), dict(SPEC["classes"][1], colour="#D98A1E")]), "colour of its own"), (only(classes=[dict(SPEC["classes"][0], colour="white"), SPEC["classes"][1]]), "white"),
                                        ([1], "not a set of fields"), (cover(rows=[dict(r, mark=True) for r in SPEC["coverage"]["rows"]]), "only one coverage row"), (cover(columns=[dict(c, counted="maybe") for c in SPEC["coverage"]["columns"]]), "yes or no")])
def test_CHECK_refused(tmp_path, spec, word):
    with pytest.raises(SystemExit) as e:
        go(tmp_path, spec)
    assert word in str(e.value)


def test_CHECK_key_zero_and_no_as_text(tmp_path):
    cl = [dict(SPEC["classes"][0], key=0), dict(SPEC["classes"][1], key=1)]
    r = go(tmp_path, only(classes=cl), members=[dict(m, **{"class": "ab".index(m["class"])}) for m in T["members"]])
    assert set(r["CLASSES"]["class"]) == {0, 1}
    co = [dict(SPEC["coverage"]["columns"][0], counted="no"), dict(SPEC["coverage"]["columns"][1], counted="yes")]
    assert go(tmp_path, cover(columns=co))["VALUES"].set_index(["item", "quantity"]).value["row one", "counted"] == "7/12"


def test_CHECK_class_without_measured_individual_is_not_judged(tmp_path, capsys):
    r = go(tmp_path, only(), cells=[dict(copy_id="c1", individual="i5", share_found=.1, dosage=.1)])
    assert pd.isna(r["VALUES"].set_index("quantity").value["low most often in one class"])
    assert r["CLASSES"].low.sum() == 1


def test_CHECK_empty_is_not_zero(tmp_path):
    cov = [dict(c, part="", whole="", sum="") if c["row"] == "r2" else c for c in T["cov"]]
    v = go(tmp_path, cover(), cov=cov)["VALUES"].set_index(["item", "quantity"]).value
    assert pd.isna(v["row two", "part / whole"]) and pd.isna(v["row two", "sum"]) and v["row one", "part / whole"] == "4/36"
    with pytest.raises(SystemExit) as e:
        go(tmp_path, cover(), cov=[dict(c, part="") if c["row"] == "r2" else c for c in T["cov"]])
    assert "part or whole is empty" in str(e.value)


@pytest.mark.parametrize("units", [(330, 1, 1, 2), (1, 1, 1, 400)])
def test_CHECK_squares_of_one_column_never_under_another(tmp_path, units, monkeypatch):
    from kweave_measure import ports_classstate as K
    got = []
    monkeypatch.setattr(K, "squares", lambda p, S, *a, **k: got.append(S))
    ks = ["k%d" % i for i in range(4)]
    col = ["#8fbfe3", "#1f4e8c", "#aa3377", "#228833"]
    go(tmp_path, dict(coverage=dict(table="cov.tsv", rows=[dict(key="r1", text="row")], columns=[dict(key=k, text=k, colour=c) for k, c in zip(ks, col)])), cov=[dict(row="r1", column=k, units=u, part=1, whole=1, sum=1) for k, u in zip(ks, units)])
    box = {c: (min(s[0] for s in got[0] if s[3] == c), max(s[0] + s[2] for s in got[0] if s[3] == c)) for c in col}
    b = [box[c] for c in col]
    assert all(x[1] < y[0] for x, y in zip(b, b[1:])) and b[-1][1] <= 142.5              # left of the bars


def test_CHECK_what_is_not_drawn_is_told(tmp_path, capsys):
    go(tmp_path, only(), cells=T["cells"] + [dict(copy_id="zz", individual="i1", share_found=1, dosage=1)], regions=T["regions"] + [dict(region="R9", contig="chr1", start0=1, end=9, contig_length=100000, text="")],
       members=T["members"] + [dict(region="R2", individual="i7", **{"class": ""})])
    t = capsys.readouterr().out
    for w in ("1 cells of a copy that is not in copies", "1 regions without a listed copy", "1 copies outside their region", "1 cells of individuals without a class"):
        assert w in t


def test_CHECK2_partly_empty_row_has_no_total(tmp_path):
    c = copy.deepcopy(T["cov"])
    c[1]["sum"] = c[3]["part"] = c[3]["whole"] = ""
    v = go(tmp_path, dict(coverage=SPEC["coverage"]), cov=c)["VALUES"].set_index(["item", "quantity"]).value
    assert pd.isna(v["row one", "sum"]) and v["row two", "sum"] == "10"
    assert v["row one", "part / whole"] == "4/36" and pd.isna(v["row two", "part / whole"])
    a = pd.read_csv(tmp_path / "page_AUDIT.tsv", sep="\t")
    assert sorted(a.item) == ["r1", "r2"]


def test_CHECK2_cells_left_out_are_in_the_audit_table(tmp_path):
    go(tmp_path)
    a = pd.read_csv(tmp_path / "page_AUDIT.tsv", sep="\t").set_index("check").value
    assert a["cells of individuals without a class, not used"] == 1
