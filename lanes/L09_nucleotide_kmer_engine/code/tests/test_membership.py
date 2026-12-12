"""MRB063 (verify pass 12 Dec 2026): family membership only from a registered, id-keyed membership table."""
import hashlib
import os
import sys

import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from nkmer import membership as MB  # noqa: E402


def _write(tmp_path, df, name="m.tsv"):
    p = os.path.join(str(tmp_path), name)
    df.to_csv(p, sep="\t", index=False)
    return p, hashlib.md5(open(p, "rb").read()).hexdigest()


def test_registered_id_table_is_read(tmp_path):
    p, md5 = _write(tmp_path, pd.DataFrame(dict(copy_id=["Gar:LOC1", "Gar:LOC2", "Mac:LOC3", "Gar:LOC2"], gene_family=["GFC139", "GFC139", "GFC139", "GFC007"])))
    t = MB.load_family_membership(p, md5)
    assert list(t.columns) == ["copy_id", "gene_family"] and len(t) == 4 and t.attrs["source_md5"] == md5
    assert t.attrs["copies_in_more_than_one_family"] == ["Gar:LOC2"]


def test_description_keyed_table_is_refused(tmp_path):
    """NEG-: the pilot rule (copies of a family = rows whose LiftOn description equals a label) is refused."""
    d = pd.DataFrame(dict(copy_id=["Gar:LOC1", "Gar:LOC2"], fam=["aerolysin-like", "c-type lectin domain"], description=["aerolysin-like", "c-type lectin domain"]))
    p, md5 = _write(tmp_path, d)
    with pytest.raises(ValueError, match="description / label column"):
        MB.load_family_membership(p, md5, family_column="description")
    with pytest.raises(ValueError, match="white space.*MRB063"):
        MB.load_family_membership(p, md5, family_column="fam")


def test_unregistered_or_changed_table_is_refused(tmp_path):
    p, md5 = _write(tmp_path, pd.DataFrame(dict(copy_id=["Gar:LOC1"], gene_family=["GFC139"])))
    with pytest.raises(ValueError, match="registered"):
        MB.load_family_membership(p, None)
    with pytest.raises(ValueError, match="not the registered md5"):
        MB.load_family_membership(p, "0" * 32)
