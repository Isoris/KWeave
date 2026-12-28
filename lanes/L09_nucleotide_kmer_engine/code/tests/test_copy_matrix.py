"""measure copy-matrix-page (29 Dec 2026): planted cells with known states, and what the page must refuse."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from kweave_measure import cli as MC  # noqa: E402

COP = [dict(copy_id=c, contig="chr1", start0=s, end=s + 900, readable=r, words=w, intact=t) for c, s, r, w, t in
       (("c2", 5000, "yes", 300, "yes"), ("c1", 1000, "yes", 500, "no"), ("c3", 9000, "no", 12, ""))]
IND = [dict(individual="i%d" % i, family="F%d" % (i % 2), group="G", mark="yes" if i == 0 else "no", control_share=.9) for i in range(4)]
CELL = [("c1", "i0", .9, 1.0), ("c1", "i1", .1, .1), ("c1", "i2", .1, .8), ("c1", "i3", .2, .1),      # found, low, unclear, found (at the limit)
        ("c2", "i0", .5, .35), ("c2", "i1", .19, .35), ("c2", "i2", .19, .34),                          # c2 / i3 has no row
        ("c3", "i0", .9, 1.0), ("other", "i0", .5, .5)]


def go(tmp, *more, cells=CELL, cop=COP, ind=IND, state=None):
    d = pd.DataFrame(cells, columns=["copy_id", "individual", "share_found", "dosage"])
    if state is not None:
        d["state"] = state
    p = {}
    for n, x in (("cells", d), ("copies", pd.DataFrame(cop)), ("individuals", pd.DataFrame(ind))):
        p[n] = str(tmp / (n + ".tsv"))
        x.to_csv(p[n], sep="\t", index=False)
    out = str(tmp / "page")
    MC.main(["copy-matrix-page", "--cells", p["cells"], "--copies", p["copies"], "--individuals", p["individuals"], "--dpi", "60", "--out", out, *more])
    return pd.read_csv(out + "_CELLS.tsv", sep="\t"), pd.read_csv(out + "_VALUES.tsv", sep="\t")


def test_POS_every_state_is_the_planted_one(tmp_path, capsys):
    c, v = go(tmp_path, "--track", "intact=model intact", "--min-words", "100")
    s = {(r.copy_id, r.individual): r.state for r in c.itertuples()}
    assert len(c) == 12
    assert [s["c1", "i%d" % i] for i in range(4)] == ["found", "low", "unclear", "found"]
    assert [s["c2", "i%d" % i] for i in range(4)] == ["found", "unclear", "low", "not measured"]
    assert {s["c3", "i%d" % i] for i in range(4)} == {"unreadable"}
    q = c.set_index(["copy_id", "individual"]).loc[("c2", "i3")]
    assert np.isnan(q.share_found) and np.isnan(q.dosage) and pd.isna(q.colour)           # a missing cell is never 0 and has no colour
    t = capsys.readouterr().out
    assert "1 rows of other copies not used" in t and "text problems 0" in t
    for x in ("png", "pdf"):
        assert os.path.getsize(tmp_path / ("page." + x)) > 1000


def test_POS_genomic_order_and_families_together(tmp_path):
    c, _ = go(tmp_path)
    assert list(dict.fromkeys(c.sort_values("x_mm").copy_id)) == ["c1", "c2", "c3"]
    assert list(dict.fromkeys(c.sort_values("y_mm").individual)) == ["i0", "i2", "i1", "i3"]


def test_NEG_no_low_copy(tmp_path, capsys):
    c, _ = go(tmp_path, cells=[(a, b, .95, 1.0) for a in ("c1", "c2") for b in ("i0", "i1", "i2", "i3")])
    assert set(c.state) == {"found", "unreadable"} and "#f28e1c" not in set(c.colour.dropna())
    assert "text problems 0" in capsys.readouterr().out


def test_given_states_are_used_but_not_for_an_unreadable_copy(tmp_path):
    c, _ = go(tmp_path, state=["found"] * 6 + ["found", "low", "low"])
    s = {(r.copy_id, r.individual): r.state for r in c.itertuples()}
    assert s["c1", "i1"] == "found" and s["c3", "i0"] == "unreadable"


@pytest.mark.parametrize("change, word", [
    (dict(cells=CELL + CELL[:1]), "occurs twice"),
    (dict(cells=CELL + [("c1", "ghost", .5, .5)]), "not in --individuals"),
    (dict(cells=[("c1", "i0", 1.2, 1.0)]), "above 1"),
    (dict(cells=[("c1", "i0", "x", 1.0)]), "not a number"),
    (dict(cells=[("zz", "i0", .5, 1.0)]), "no row"),
    (dict(state=["lost"] * 9), "none of"),
    (dict(cop=[dict(COP[0]), dict(COP[1], contig="chr2")]), "one contig"),
    (dict(cop=[dict(COP[0], readable="maybe")]), "yes or no"),
    (dict(ind=[dict(IND[0]), dict(IND[1]), dict(IND[2], group="H"), dict(IND[3])]), "two groups")])
def test_refused(tmp_path, change, word):
    with pytest.raises(SystemExit) as e:
        go(tmp_path, **change)
    assert word in str(e.value)


def test_unknown_kind_is_refused(tmp_path):
    d = pd.DataFrame(CELL, columns=["copy_id", "individual", "share_found", "dosage"])
    d["kind"] = np.where(d.share_found < .2, "no reads", "")
    with pytest.raises(SystemExit) as e:
        _kind(tmp_path, d)
    assert "also hold no reads" in str(e.value)


def _kind(tmp, d):
    go(tmp)
    d.to_csv(tmp / "cells.tsv", sep="\t", index=False)
    MC.main(["copy-matrix-page", "--cells", str(tmp / "cells.tsv"), "--copies", str(tmp / "copies.tsv"), "--individuals", str(tmp / "individuals.tsv"), "--kinds", "unique reads", "--out", str(tmp / "p2")])
