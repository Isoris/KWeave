"""K-N16 (closing-patch confirmation of 16 Dec 2026): method_reference of a membership registry row names a file and its
md5; the file is opened and the md5 compared (as for the membership table itself). Missing file or other md5: refused."""
import hashlib
import os
import sys

import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from nkmer import membership as MB  # noqa: E402


def _setup(tmp_path, method_reference):
    d = str(tmp_path)
    t = os.path.join(d, "members.tsv")
    pd.DataFrame(dict(copy_id=["Gar:LOC1"], family_id=["GFC1"])).to_csv(t, sep="\t", index=False)
    reg = os.path.join(d, "reg.tsv")
    pd.DataFrame([dict(path="members.tsv", md5=hashlib.md5(open(t, "rb").read()).hexdigest(), copy_column="copy_id", family_column="family_id",
                       id_space="HOGweave copy key", membership_basis="sequence clustering (MMseqs2)",
                       method_reference=method_reference)]).to_csv(reg, sep="\t", index=False)
    return t, reg


def _source(tmp_path, text="cluster\tmember\nc1\tGar:LOC1\n"):
    p = tmp_path / "clu.tsv"
    p.write_text(text, encoding="utf-8")
    return str(p), hashlib.md5(p.read_bytes()).hexdigest()


def test_K_N16_method_reference_file_missing_is_refused(tmp_path):
    t, reg = _setup(tmp_path, str(tmp_path / "not_there" / "clu.tsv") + " " + "a" * 32)
    with pytest.raises(ValueError, match=r"method_reference .*not found.*refused"):
        MB.load_family_membership(t, registry=reg)


def test_K_N16_method_reference_md5_differs_is_refused(tmp_path):
    src, m = _source(tmp_path)
    t, reg = _setup(tmp_path, src + " " + "b" * 32)
    with pytest.raises(ValueError, match=r"method_reference .*md5 %s is not the registered md5 b{32}.*refused" % m):
        MB.load_family_membership(t, registry=reg)


def test_K_N16_method_reference_file_and_md5_equal_is_read(tmp_path):
    src, m = _source(tmp_path)
    t, reg = _setup(tmp_path, "clu.tsv " + m)                     # a relative path is read beside the registry, like `path`
    fm = MB.load_family_membership(t, registry=reg)
    assert fm.attrs["method_reference"] == "%s md5 %s" % (src.replace("\\", "/"), m)
