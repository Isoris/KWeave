"""Gene-family membership from a REGISTERED membership table only (method-backlog item MRB063; verify pass and
re-verify of 12 Dec 2026, N16).

The cohort pilot scripts chose the copies of a panel family by equality of the LiftOn description text (a name-based
grouping, under review as MRB063). The package never does that. A family -> copy membership enters only through
load_family_membership(path, registry=<registry file>):

  - the table must be a row of the registry file (a TSV with the columns path, md5, copy_column, family_column,
    id_space, membership_basis, method_reference); the md5 is read from the registry, never from the caller, and
    compared with the file;
  - membership_basis says how the membership was made. A basis that is empty, 'not stated', or a label / description /
    name / symbol / text match is refused for family grouping, however the values look;
  - method_reference gives the path AND md5 of the table or run that produced the membership (sequence clustering,
    domain architecture, gene tree ...); it is required for every accepted basis (12 Dec 2026 confirmation pass); the
    named file is opened and its md5 compared (K-N16, 17 Dec 2026): a missing file or another md5 is refused;
  - family values that read like a name ('aerolysin-like') cannot be refused by their form alone (an id can look like
    a word): they are counted (attrs n_label_form_values) and the export reports the count in its header;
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
REGISTRY_COLUMNS = ("path", "md5", "copy_column", "family_column", "id_space", "membership_basis", "method_reference")
REFUSED_BASIS_WORDS = ("label", "description", "desc", "name", "symbol", "text", "product", "title", "not stated", "unknown")
_WS = re.compile(r"\s")
_MD5 = re.compile(r"\b[0-9a-fA-F]{32}\b")
# family values that read like a name rather than an id (e.g. 'aerolysin-like', 'c-type_lectin_domain'): counted and
# reported, never refused by form alone (an id can look like a word; N16 remainder)
LABEL_FORM = re.compile(r"(?i)(like|domain|protein|containing|putative|uncharacteri[sz]ed|family|receptor|factor|kinase)"
                        r"|^[A-Za-z]+([-_][A-Za-z]+)+$")


def label_form_values(values):
    """The distinct family values whose form reads like a name / description (LABEL_FORM)."""
    return sorted({str(v) for v in values if LABEL_FORM.search(str(v))})


def check_method_reference(ref, path, base=None):
    """N16 remainder: the registry row must name the table or run that produced the membership: '<path> <md5>' (any
    separator) with a 32-hex md5. K-N16 (closing-patch confirmation, 16 Dec 2026): the named file is opened and its md5
    compared with the stated md5, as for the membership table; a missing file, a folder or another md5 is refused. A
    relative path is read beside the registry (base), like the registry's `path`. Returns (absolute path, md5)."""
    ref = str(ref or "").strip()
    m = _MD5.search(ref)
    rest = (_MD5.sub("", ref).strip(" |;,\t") if m else "")
    if not m or not rest:
        raise ValueError(f"family membership table {path}: method_reference {ref!r} in the registry must give the path AND md5 of the table "
                         "or run that produced the membership (e.g. 'F:/runs/orthofinder/N0.tsv 0123...cdef'); refused (MRB063)")
    want = m.group().lower()
    src = rest if os.path.isabs(rest) or base is None else os.path.join(base, rest)
    if not os.path.isfile(src):
        raise ValueError(f"family membership table {path}: method_reference file {rest!r} not found (read as {src}); the reference is "
                         "checked against the file, not only its form: refused (K-N16, MRB063)")
    got = _md5(src)
    if got != want:
        raise ValueError(f"family membership table {path}: method_reference file {src}: md5 {got} is not the registered md5 {want}: "
                         "refused (K-N16, MRB063) {data version}")
    return os.path.abspath(src).replace("\\", "/"), want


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


def load_family_membership(path, registry=None, copy_column=None, family_column=None, registry_md5=None):
    """Family membership from a registered id-keyed table (see the module text). copy_column / family_column, when
    given, must equal the registry row. registry_md5 (WL142 verify fix 6): the pinned md5 of the registry file; when given
    a registry with another md5 is refused; the registry md5 is always recorded (attrs registry_md5, registry_pinned).
    A method_reference that names the membership table itself is refused (circular). Raises ValueError when a rule is broken."""
    if not path:
        raise ValueError("family membership needs the path of a registered table (MRB063)")
    row = registry_row(path, registry)
    reg_md5 = _md5(str(registry))
    if registry_md5 and str(registry_md5).strip().lower() != reg_md5:
        raise ValueError(f"membership registry {registry}: md5 {reg_md5} is not the pinned registry md5 {registry_md5!r}: refused "
                         "(a registry rewritten after the pin is not accepted)")
    basis = str(row["membership_basis"]).strip()
    if not basis or re.search(r"\b(" + "|".join(re.escape(w) for w in REFUSED_BASIS_WORDS) + r")s?\b", basis.lower()):
        raise ValueError(f"family membership table {path}: membership_basis {basis!r} in the registry is refused for family grouping "
                         "(label / description / name match, or not stated; MRB063)")
    if not str(row["id_space"]).strip():
        raise ValueError(f"family membership table {path}: id_space not stated in the registry")
    # every accepted basis (sequence clustering, domain architecture, gene tree / orthology, curated ...) names its source
    mref_path, mref_md5 = check_method_reference(row.get("method_reference", ""), path, base=os.path.dirname(os.path.abspath(str(registry))))
    if os.path.isfile(path) and (_norm(mref_path) == _norm(os.path.abspath(path)) or mref_md5 == _md5(path)):
        raise ValueError(f"family membership table {path}: method_reference names the membership table itself ({mref_path}): circular, "
                         "refused (name the clustering / orthology run or table that produced it)")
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
    lf = label_form_values(t.gene_family)
    t.attrs.update(registry_md5=reg_md5, registry_pinned=bool(registry_md5),
                   registry=os.path.abspath(str(registry)).replace("\\", "/"), source_path=os.path.abspath(path).replace("\\", "/"), source_md5=got,
                   id_space=row["id_space"], membership_basis=basis, method_reference=f"{mref_path} md5 {mref_md5}",
                   n_copies=int(t.copy_id.nunique()), n_families=int(t.gene_family.nunique()),
                   copies_in_more_than_one_family=sorted(multi[multi > 1].index),
                   n_label_form_values=len(lf), label_form_values=lf[:20])
    return t


def recheck(fm):
    """N21: a membership table handed to the export is not trusted on its attrs. The registry row named in
    attrs['registry'] / attrs['source_path'] is read again, the file is loaded again through load_family_membership (md5
    from the registry, compared with the file), and the handed table must hold the same (copy_id, gene_family) rows.
    Returns the table loaded from the file."""
    reg, src = fm.attrs.get("registry"), fm.attrs.get("source_path")
    if not reg or not src:
        raise ValueError("family_membership must come from membership.load_family_membership(path, registry=...) (attrs registry / "
                         "source_path missing; MRB063)")
    t = load_family_membership(src, registry=reg, registry_md5=fm.attrs.get("registry_md5"))
    if fm.attrs.get("source_md5") and fm.attrs["source_md5"] != t.attrs["source_md5"]:
        raise ValueError(f"family_membership: attrs md5 {fm.attrs['source_md5']} is not the md5 of {src} ({t.attrs['source_md5']}): refused")
    cols = [c for c in ("copy_id", "gene_family") if c in fm]
    if cols != ["copy_id", "gene_family"]:
        raise ValueError("family_membership needs the columns copy_id and gene_family of load_family_membership")
    a = set(zip(fm.copy_id.astype(str), fm.gene_family.astype(str)))
    b = set(zip(t.copy_id.astype(str), t.gene_family.astype(str)))
    if a != b:
        raise ValueError(f"family_membership: the handed table differs from the registered file {src} ({len(a - b)} row(s) not in the file, "
                         f"{len(b - a)} file row(s) missing): refused, only the registered file is used")
    return t
