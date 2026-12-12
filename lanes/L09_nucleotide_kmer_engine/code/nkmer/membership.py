"""Gene-family membership from a REGISTERED membership table only (method-backlog item MRB063, verify pass 12 Dec 2026).

The cohort pilot scripts chose the copies of a panel family by equality of the LiftOn description text (a name-based
grouping, under review as MRB063). The package never does that. A family -> copy membership enters only through
load_family_membership(path, md5, copy_column, family_column):

  - the file must have the md5 the caller registered (a changed or other file is refused);
  - the copy and family columns must exist and hold ids: a column whose name says it is a description / label / product /
    name / symbol, or whose values hold white space, is refused (a description-keyed table is not a membership table);
  - no copy id is empty; a row repeated exactly is one row; the same copy in two families is kept (a copy can belong to
    two families) and reported in the returned attrs.

Returns a DataFrame (copy_id, gene_family) with attrs source_path, source_md5, n_copies, n_families, copies_in_more_than_one_family.
"""
from __future__ import annotations

import hashlib
import os
import re

import pandas as pd

DESCRIPTION_WORDS = ("description", "desc", "label", "product", "name", "symbol", "title", "annotation_text", "note")
_WS = re.compile(r"\s")


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _is_description_column(name):
    n = str(name).lower()
    return any(w == n or n.endswith("_" + w) or n.startswith(w + "_") or w in n.split("_") for w in DESCRIPTION_WORDS)


def load_family_membership(path, md5, copy_column="copy_id", family_column="gene_family"):
    """Family membership from a registered id-keyed table (see the module text). Raises ValueError when a rule is broken."""
    if not path or not md5:
        raise ValueError("family membership needs a registered table: path AND md5 (MRB063: no membership by description label)")
    if not os.path.isfile(path):
        raise ValueError(f"family membership table not found: {path}")
    got = _md5(path)
    if got.lower() != str(md5).lower():
        raise ValueError(f"family membership table {path}: md5 {got} is not the registered md5 {md5}: refused")
    for c in (copy_column, family_column):
        if _is_description_column(c):
            raise ValueError(f"key column {c!r} is a description / label column: family membership is taken from ids only (MRB063)")
    t = pd.read_csv(path, sep="\t", comment="#", dtype=str, keep_default_na=False)
    miss = [c for c in (copy_column, family_column) if c not in t]
    if miss:
        raise ValueError(f"family membership table {path} has no column {miss}")
    t = t[[copy_column, family_column]].rename(columns={copy_column: "copy_id", family_column: "gene_family"})
    for c in ("copy_id", "gene_family"):
        if (t[c].str.strip() == "").any():
            raise ValueError(f"family membership table {path}: empty {c} cell")
        ws = t[c][t[c].str.contains(_WS)]
        if len(ws):
            raise ValueError(f"family membership table {path}: {c} values hold white space (e.g. {ws.iloc[0]!r}): a description, not an id "
                             "(MRB063: family membership by description label is refused)")
    t = t.drop_duplicates().reset_index(drop=True)
    multi = t.groupby("copy_id").gene_family.nunique()
    t.attrs.update(source_path=os.path.abspath(path).replace("\\", "/"), source_md5=got, n_copies=int(t.copy_id.nunique()),
                   n_families=int(t.gene_family.nunique()), copies_in_more_than_one_family=sorted(multi[multi > 1].index))
    return t
