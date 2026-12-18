"""WL58 W3.1 (kweave11; kweave10.formula with the F3 error messages): minimal declarative interface over the object graph of one cluster. It drives the cluster reports.

SUPPORTED (nothing else):

1. Nesting formula   ~ cluster / <level> / <level> ...
   Sample levels:  group, family, fish          (how the fish are split)
   Object levels:  copy, OG, tree_group, domain_type, architecture, feature_bin
   - The first level must be 'cluster'. Sample levels and object levels may be mixed in any order; each may appear once.
   - At most two object levels; when there are two, the second must be 'copy' (copies inside the items of the first).
   - Result: one row per combination (sample keys x object keys) with n_fish, mean and sd of the dosage over the fish
     of the cell. Without an object level the value is the locus total of the eligible copies.
   - Item dosage = sum of the dosage of the member copies (inferred from whole-copy markers; dosage is not copy number).
   - 'group' needs a repertoire group; a cluster without one raises FormulaError. Fish without a group are left out
     whenever 'group' is in the formula.

2. Model formula     <target>[@<object level>] ~ <term> [+ <term>]
   Targets: dosage, composition (dosage / locus total of the fish), total (no @level).
   Terms:   group, family (each once; order matters: sums of squares are sequential in the written order).
   - Result: one row with the share of the sums of squares of each term in the written order and the residual, as
     trace share and as item-mean share (kweave09.w2.partition / shares). No p value is produced here.

Not supported: interactions, random-effect syntax, transformations, other levels (cluster_allele, diplotype, domain
instance, residue, karyotype, phenotype, time point), more than one cluster. An unsupported formula raises FormulaError
with this grammar."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import w2 as G

SAMPLE = ("group", "family", "fish")
OBJECT = {"copy": "copy", "OG": "evolutionary group: OG", "tree_group": "evolutionary group: tree group (HOG / residual)", "domain_type": "domain type",
          "architecture": "domain architecture", "feature_bin": "feature bin (overlapping)"}
TARGETS = ("dosage", "composition", "total")
TERMS = ("group", "family")
GRAMMAR = ("supported: '~ cluster / <levels>' with sample levels group, family, fish and object levels " + ", ".join(OBJECT) +
           " (at most two object levels, the second = copy); or '<dosage|composition>@<object level> ~ group + family', 'total ~ group + family'")


class FormulaError(ValueError):
    pass


class ClusterGraph:
    """One cluster: X (fish x eligible copies), fish ids, family, group ('' = none), layers {layer name: (member, items)}."""

    def __init__(self, name, X, fish, family, group, layers):
        self.name, self.X = name, np.asarray(X, float)
        self.fish, self.family, self.group = np.asarray(fish), np.asarray(family), np.asarray(group).astype(str)
        self.layers = {k: (m, list(it)) for k, m, it in layers}
        self.has_group = bool((self.group != "").any())

    def layer(self, level):
        name = OBJECT[level]
        if name not in self.layers:
            raise FormulaError(f"the cluster {self.name} has no layer for the level '{level}'")
        return self.layers[name]


def parse(formula):
    f = formula.strip()
    if "~" not in f:
        raise FormulaError(f"no '~' in '{formula}'; {GRAMMAR}")
    lhs, rhs = (s.strip() for s in f.split("~", 1))
    if lhs == "":
        lv = [s.strip() for s in rhs.split("/")]
        if not lv or lv[0] != "cluster":
            raise FormulaError(f"a nesting formula starts with 'cluster'; {GRAMMAR}")
        lv = lv[1:]
        bad = [x for x in lv if x not in SAMPLE and x not in OBJECT]
        if bad or len(set(lv)) != len(lv):
            raise FormulaError(f"unsupported or repeated level {bad or lv}; {GRAMMAR}")
        obj = [x for x in lv if x in OBJECT]
        if len(obj) > 2 or (len(obj) == 2 and obj[1] != "copy"):
            raise FormulaError(f"at most two object levels, the second = copy; {GRAMMAR}")
        return dict(kind="nesting", sample=[x for x in lv if x in SAMPLE], object=obj, text=f)
    m = re.fullmatch(r"(\w+)(?:@(\w+))?", lhs)
    if not m or m.group(1) not in TARGETS:
        raise FormulaError(f"unsupported target '{lhs}'; {GRAMMAR}")
    target, level = m.group(1), m.group(2)
    if target == "total" and level is not None:
        raise FormulaError(f"'total' takes no level (write 'total ~ ...'); {GRAMMAR}")
    if target != "total" and level is None:
        raise FormulaError(f"'{target}' needs '@<object level>' (for example '{target}@copy ~ ...'); {GRAMMAR}")
    if level is not None and level not in OBJECT:
        raise FormulaError(f"unknown object level '{level}' after '@'; {GRAMMAR}")
    terms = [s.strip() for s in rhs.split("+")]
    if not terms or any(t not in TERMS for t in terms) or len(set(terms)) != len(terms):
        raise FormulaError(f"unsupported terms {terms}; {GRAMMAR}")
    return dict(kind="model", target=target, level=level, terms=terms, text=f)


def _values(g, obj):
    """(matrix fish x objects, DataFrame of object keys)."""
    if not obj:
        return g.X.sum(1, keepdims=True), pd.DataFrame({"object": ["locus total of the eligible copies"]})
    m, items = g.layer(obj[0])
    if len(obj) == 1:
        return G.aggregate(g.X, m), pd.DataFrame({obj[0]: items})
    cop = g.layer("copy")[1]
    pairs = [(items[j], i) for j in range(m.shape[1]) for i in np.where(m[:, j])[0]]
    return g.X[:, [i for _, i in pairs]], pd.DataFrame({obj[0]: [a for a, _ in pairs], "copy": [cop[i] for _, i in pairs]})


def evaluate(formula, g):
    """Returns a DataFrame; the formula text is kept in .attrs['formula']."""
    p = parse(formula)
    if p["kind"] == "nesting":
        if "group" in p["sample"] and not g.has_group:
            raise FormulaError(f"the cluster {g.name} has no repertoire group; '{formula}' cannot be evaluated")
        use = g.group != "" if "group" in p["sample"] else np.ones(len(g.fish), bool)
        V, keys = _values(g, p["object"])
        cols = {"group": g.group, "family": g.family, "fish": g.fish}
        if p["sample"]:
            lab = pd.DataFrame({k: cols[k][use] for k in p["sample"]})
            cells = list(lab.groupby(p["sample"], sort=True).indices.items())
        else:
            lab, cells = None, [((), np.arange(int(use.sum())))]
        Vu = V[use]
        out = []
        for key, idx in cells:
            key = key if isinstance(key, tuple) else (key,)
            d = keys.copy()
            for k, v in zip(p["sample"], key):
                d.insert(0, k, v) if k not in d else None
            d["n_fish"] = len(idx)
            d["mean"] = Vu[idx].mean(0)
            d["sd"] = Vu[idx].std(0, ddof=1) if len(idx) > 1 else np.nan
            out.append(d)
        res = pd.concat(out, ignore_index=True)
        res = res[[*p["sample"], *[c for c in res.columns if c not in p["sample"]]]]
    else:
        if "group" in p["terms"] and not g.has_group:
            raise FormulaError(f"the cluster {g.name} has no repertoire group; '{formula}' cannot be evaluated")
        use = g.group != "" if "group" in p["terms"] else np.ones(len(g.fish), bool)
        tot = g.X.sum(1)
        if p["target"] == "total":
            Y = tot[use][:, None]
        else:
            Y = _values(g, [p["level"]])[0][use]
            if p["target"] == "composition":
                Y = Y / tot[use][:, None]
        grp = g.group[use] if "group" in p["terms"] else None
        fam = g.family[use]
        sh = G.shares(G.partition(Y, grp, fam if "family" in p["terms"] else np.zeros(len(fam), int)))
        res = {"formula": p["text"], "n_fish": int(use.sum()), "n_items": Y.shape[1]}
        for w in ("trace", "item_mean"):
            if p["terms"] == ["group", "family"]:
                a, b, r = sh[f"share_group_{w}"], sh[f"share_family_given_group_{w}"], sh[f"share_residual_{w}"]
                res.update({f"share_group_{w}": a, f"share_family_given_group_{w}": b, f"share_residual_{w}": r})
            elif p["terms"] == ["family", "group"]:
                res.update({f"share_family_{w}": sh[f"share_family_{w}"], f"share_group_given_family_{w}": sh[f"share_group_given_family_{w}"], f"share_residual_{w}": sh[f"share_residual_{w}"]})
            elif p["terms"] == ["family"]:
                res.update({f"share_family_{w}": sh[f"share_family_{w}"], f"share_residual_{w}": 1 - sh[f"share_family_{w}"]})
            else:
                res.update({f"share_group_{w}": sh[f"share_group_{w}"], f"share_residual_{w}": 1 - sh[f"share_group_{w}"]})
        res = pd.DataFrame([res])
    res.attrs["formula"] = p["text"]
    return res
