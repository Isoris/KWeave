"""MRB063 (verify pass and re-verify of 12 Dec 2026): family membership only from a table registered in a membership
registry (path, md5, key columns, id space, membership basis); md5 read from the registry, never from the caller."""
import hashlib
import os
import sys

import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from nkmer import membership as MB  # noqa: E402


def _write(tmp_path, df, name="m.tsv", family_column="gene_family", basis="sequence-derived (OrthoFinder HOG of the catalogue)", md5=None):
    p = os.path.join(str(tmp_path), name)
    df.to_csv(p, sep="\t", index=False)
    m = md5 or hashlib.md5(open(p, "rb").read()).hexdigest()
    reg = os.path.join(str(tmp_path), "REGISTRY.tsv")
    src = os.path.join(str(tmp_path), "N0.tsv")                       # K-N16: the method reference is a real file with its md5
    with open(src, "w") as fh:
        fh.write("HOG\tmembers\nN0.HOG1\tLOC1\n")
    pd.DataFrame([dict(path=p, md5=m, copy_column="copy_id", family_column=family_column, id_space="GFC", membership_basis=basis,
                       method_reference=src + " " + hashlib.md5(open(src, "rb").read()).hexdigest())]).to_csv(
        reg, sep="\t", index=False)
    return p, reg, m


def test_registered_id_table_is_read(tmp_path):
    p, reg, md5 = _write(tmp_path, pd.DataFrame(dict(copy_id=["Gar:LOC1", "Gar:LOC2", "Mac:LOC3", "Gar:LOC2"], gene_family=["GFC139", "GFC139", "GFC139", "GFC007"])))
    t = MB.load_family_membership(p, registry=reg)
    assert list(t.columns) == ["copy_id", "gene_family"] and len(t) == 4 and t.attrs["source_md5"] == md5
    assert t.attrs["copies_in_more_than_one_family"] == ["Gar:LOC2"] and t.attrs["id_space"] == "GFC"


def test_description_keyed_table_is_refused(tmp_path):
    """NEG-: the pilot rule (copies of a family = rows whose LiftOn description equals a label) is refused."""
    d = pd.DataFrame(dict(copy_id=["Gar:LOC1", "Gar:LOC2"], fam=["aerolysin-like", "c-type lectin domain"], description=["aerolysin-like", "c-type lectin domain"]))
    p, reg, _ = _write(tmp_path, d, family_column="description")
    with pytest.raises(ValueError, match="description / label column"):
        MB.load_family_membership(p, registry=reg)
    p, reg, _ = _write(tmp_path, d, family_column="fam")
    with pytest.raises(ValueError, match="white space.*MRB063"):
        MB.load_family_membership(p, registry=reg)


def test_unregistered_or_changed_table_is_refused(tmp_path):
    p, reg, _ = _write(tmp_path, pd.DataFrame(dict(copy_id=["Gar:LOC1"], gene_family=["GFC139"])))
    with pytest.raises(ValueError, match="registry"):
        MB.load_family_membership(p, None)
    other = os.path.join(str(tmp_path), "other.tsv")
    pd.DataFrame(dict(copy_id=["Gar:LOC1"], gene_family=["GFC139"])).to_csv(other, sep="\t", index=False)
    with pytest.raises(ValueError, match="not a row of the registry"):
        MB.load_family_membership(other, registry=reg)
    open(p, "a").write("Gar:LOC9\tGFC139\n")                                          # changed after registration
    with pytest.raises(ValueError, match="not the registered md5"):
        MB.load_family_membership(p, registry=reg)
