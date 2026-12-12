"""Gene-family membership from a REGISTERED membership table only (method-backlog item MRB063; verify pass and
re-verify of 12 Dec 2026, N16).

The cohort pilot scripts chose the copies of a panel family by equality of the LiftOn description text (a name-based
grouping, under review as MRB063). The package never does that. A family -> copy membership enters only through
load_family_membership(path, registry=<registry file>):

  - the table must be a row of the registry file (a TSV with the columns path, md5, copy_column, family_column,
    id_space, membership_basis); the md5 is read from the registry, never from the caller, and compared with the file;
  - membership_basis says how the membership was made. A basis that is empty, 'not stated', or a label / description /
    name / symbol / text match is refused for family grouping, however the values look;
  - the copy and family columns of the registry row must exist and hold ids: a column whose name says it is a
    description / label / product / name / symbol, or whose values hold white space, is refused;
  - no copy id is empty; a row repeated exactly is one row; the same copy in two families is kept (a copy can belong to
    two families) and reported in the returned attrs.

Returns a DataFrame (copy_id, gene_family) with attrs registry, source_path, source_md5, id_space, membership_basis,
n_copies, n_families, copies_in_more_than_one_family. export.export_all(family_membership=...) uses it for the
gene_family of copy features.
"""
from __future__ import annotations

import hashlib
import os
import re

import pandas as pd

DESCRIPTION_WORDS = ("description", "desc", "label", "product", "name", "symbol", "title", "annotation_text", "note")
REGISTRY_COLUMNS = ("path", "md5", "copy_column", "family_column", "id_space", "membership_basis")
REFUSED_BASIS_WORDS = ("label", "description", "desc", "name", "symbol", "text", "product", "title", "not stated", "unknown")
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


def _norm(p):
    return os.path.normcase(os.path.abspath(str(p)))


def registry_row(path, registry):
    """The registry row (dict) of a membership table; refused when the registry or the row is missing."""
    if registry is None or not isinstance(registry, (str, os.PathLike)) or not os.path.isfile(str(registry)):
        raise ValueError(f"family membership needs registry=<registry TSV with columns {REGISTRY_COLUMNS}>; got {registry!r} "
                         "(MRB063: no membership by description label, no md5 from the caller)")
    r = pd.read_csv(registry, sep="\t", comment="#", dtype=str, keep_default_na=False)
    miss = [c for c in REGISTRY_COLUMNS if c not in r]
    if miss:
        raise ValueError(f"membership registry {registry}: columns {miss} missing (needs {REGISTRY_COLUMNS})")
    base = os.path.dirname(os.path.abspath(str(registry)))
    hit = [row for row in r.to_dict("records") if _norm(row["path"] if os.path.isabs(row["path"]) else os.path.join(base, row["path"])) == _norm(path)]
    if not hit:
        raise ValueError(f"family membership table {path} is not a row of the registry {registry}: refused")
    if len(hit) > 1:
        raise ValueError(f"family membership table {path} has {len(hit)} rows in the registry {registry}: one row per table")
    return hit[0]


def load_family_membership(path, registry=None, copy_column=None, family_column=None):
    """Family membership from a registered id-keyed table (see the module text). copy_column / family_column, when
    given, must equal the registry row. Raises ValueError when a rule is broken."""
    if not path:
        raise ValueError("family membership needs the path of a registered table (MRB063)")
    row = registry_row(path, registry)
    basis = str(row["membership_basis"]).strip()
    if not basis or re.search(r"\b(" + "|".join(re.escape(w) for w in REFUSED_BASIS_WORDS) + r")s?\b", basis.lower()):
        raise ValueError(f"family membership table {path}: membership_basis {basis!r} in the registry is refused for family grouping "
                         "(label / description / name match, or not stated; MRB063)")
    if not str(row["id_space"]).strip():
        raise ValueError(f"family membership table {path}: id_space not stated in the registry")
    cc, fc = row["copy_column"], row["family_column"]
    for given, reg, what in ((copy_column, cc, "copy_column"), (family_column, fc, "family_column")):
        if given and given != reg:
            raise ValueError(f"{what} {given!r} differs from the registry ({reg!r})")
    if not os.path.isfile(path):
        raise ValueError(f"family membership table not found: {path}")
    md5 = str(row["md5"]).strip().lower()
    got = _md5(path)
    if not re.fullmatch(r"[0-9a-f]{32}", md5) or got != md5:
        raise ValueError(f"family membership table {path}: md5 {got} is not the registered md5 {md5!r}: refused")
    for c in (cc, fc):
        if _is_description_column(c):
            raise ValueError(f"key column {c!r} is a description / label column: family membership is taken from ids only (MRB063)")
    t = pd.read_csv(path, sep="\t", comment="#", dtype=str, keep_default_na=False)
    miss = [c for c in (cc, fc) if c not in t]
    if miss:
        raise ValueError(f"family membership table {path} has no column {miss}")
    t = t[[cc, fc]].rename(columns={cc: "copy_id", fc: "gene_family"})
    for c in ("copy_id", "gene_family"):
        if (t[c].str.strip() == "").any():
            raise ValueError(f"family membership table {path}: empty {c} cell")
        ws = t[c][t[c].str.contains(_WS)]
        if len(ws):
            raise ValueError(f"family membership table {path}: {c} values hold white space (e.g. {ws.iloc[0]!r}): a description, not an id "
                             "(MRB063: family membership by description label is refused)")
    t = t.drop_duplicates().reset_index(drop=True)
    multi = t.groupby("copy_id").gene_family.nunique()
    t.attrs.update(registry=os.path.abspath(str(registry)).replace("\\", "/"), source_path=os.path.abspath(path).replace("\\", "/"), source_md5=got,
                   id_space=row["id_space"], membership_basis=basis, n_copies=int(t.copy_id.nunique()),
                   n_families=int(t.gene_family.nunique()), copies_in_more_than_one_family=sorted(multi[multi > 1].index))
    return t
