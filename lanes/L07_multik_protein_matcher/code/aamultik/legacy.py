"""Legacy measures, kept exactly, as named modes.

These are frozen verbatim copies of the functions the existing analyses use. They are NOT rewritten on the
sparse engine, so that their values stay bit-identical to the tables of record. The regression tests compare
them (a) with the live source files, function by function, and (b) with stored values of the table of record.

Mode names and sources
  legacy_j4_distinct_set     unweighted set Jaccard of distinct amino-acid 4-mers = the manuscript's J4
                             (method card M136; lane W40b reproduced all stored values).
                             Source: F:/data/Siluriformes_comparative_v1.0/_orthogroup_pairs_divergence_2026-10-29/
                             code/s1_pairs_identity_jaccard.py  (kmers(), work(): jac = len(ka & kb) / max(1, len(ka | kb)))
                             Same expression in W40b code/common.py measures() and in E4 e4_04_paralog_kaks.py kmers().
  legacy_w40b_measures       (set Jaccard, multiset Jaccard, containment of the smaller set) of W40b common.measures().
  legacy_weighted_jaccard_c06  weighted Jaccard (sum min / sum max of 4-mer counts, windows restricted to the 20
                             standard residues) of the within-domain comparison.
                             Source: F:/data/Siluriformes_comparative_v1.0/_domain_architecture_capsule_2026-10-30/
                             code/common.py  (kmer_counts(), kmer_metrics()), called by c06_within_domain.py.

Differences from the new sparse engine (profiles.py), all deliberate and tested:
  - legacy_j4_distinct_set takes the characters as written (an 'X' is part of a k-mer) and returns 0 for a
    protein shorter than k (max(1, ...) guard); the new engine skips such windows and returns NA.
  - legacy_weighted_jaccard_c06 skips non-standard windows like the new engine, but returns 0 when only one
    side has no valid window (nan when both have none); the new engine returns NA in both cases.
  - on sequences made only of the 20 standard residues and at least k long, legacy_j4_distinct_set equals
    the new jaccard_set at k = 4, and legacy_weighted_jaccard_c06 equals the new jaccard_multiset at k = 4.

None of these values establishes orthology.
"""
import ast
import collections

AA20 = set("ACDEFGHIKLMNPQRSTVWY")

SOURCES = {
    "s1": "F:/data/Siluriformes_comparative_v1.0/_orthogroup_pairs_divergence_2026-10-29/code/s1_pairs_identity_jaccard.py",
    "w40b": "F:/data/manuscript_ready/_worklines_2026-11-26/W40b_kmer_jaccard_identity/code/common.py",
    "c06": "F:/data/Siluriformes_comparative_v1.0/_domain_architecture_capsule_2026-10-30/code/common.py",
}


# ---- s1_pairs_identity_jaccard.py (verbatim) ---------------------------------------------------------------
def s1_kmers(s, k=4):
    return {s[i:i + k] for i in range(len(s) - k + 1)}


def legacy_j4_distinct_set(a, b, k=4):
    """THE one-to-one analysis measure (M136 / W40b): distinct-set Jaccard, k = 4 by default.
    Input as the legacy script gives it: sequence with the terminal '*' removed (str.rstrip('*')), nothing else."""
    ka, kb = s1_kmers(a, k), s1_kmers(b, k)
    return len(ka & kb) / max(1, len(ka | kb))


def legacy_prepare(seq):
    """the only cleaning the legacy scripts apply before the 4-mer step"""
    return str(seq).rstrip("*")


# ---- W40b common.py (verbatim) -----------------------------------------------------------------------------
def w40b_kset(s, k):
    return {s[i:i + k] for i in range(len(s) - k + 1)}


def w40b_kcount(s, k):
    return collections.Counter(s[i:i + k] for i in range(len(s) - k + 1))


def legacy_w40b_measures(a, b, k):
    """set Jaccard (the manuscript measure), multiset (weighted) Jaccard, containment of the smaller set."""
    A, Bs = w40b_kset(a, k), w40b_kset(b, k)
    inter = len(A & Bs)
    uni = len(A | Bs)
    jac = inter / max(1, uni)
    ca, cb = w40b_kcount(a, k), w40b_kcount(b, k)
    mn = sum(min(v, cb[x]) for x, v in ca.items() if x in cb)
    mx = sum(ca.values()) + sum(cb.values()) - mn
    wj = mn / max(1, mx)
    cont = inter / max(1, min(len(A), len(Bs)))
    return jac, wj, cont


# ---- _domain_architecture_capsule common.py (verbatim) ------------------------------------------------------
def c06_kmer_counts(seq, k=4):
    s = seq.upper()
    cnt, loc, nv, ne = collections.Counter(), collections.defaultdict(list), 0, 0
    for i in range(len(s) - k + 1):
        w = s[i:i + k]
        if all(c in AA20 for c in w):
            cnt[w] += 1
            loc[w].append(i + 1)
            nv += 1
        else:
            ne += 1
    return cnt, loc, nv, ne


def c06_kmer_metrics(ca, cb):
    """set Jaccard, containment (shared unique / smaller set), count-vector cosine, weighted Jaccard (sum min / sum max)."""
    sa, sb = set(ca), set(cb)
    inter = len(sa & sb)
    union = len(sa | sb)
    jac = inter / union if union else float("nan")
    small = min(len(sa), len(sb))
    cont = inter / small if small else float("nan")
    dot = sum(v * cb[k] for k, v in ca.items() if k in cb)
    na = sum(v * v for v in ca.values()) ** 0.5
    nb = sum(v * v for v in cb.values()) ** 0.5
    cos = dot / (na * nb) if na and nb else float("nan")
    keys = sa | sb
    smin = sum(min(ca.get(k, 0), cb.get(k, 0)) for k in keys)
    smax = sum(max(ca.get(k, 0), cb.get(k, 0)) for k in keys)
    wj = smin / smax if smax else float("nan")
    return jac, cont, cos, wj, inter, len(sa), len(sb)


def legacy_weighted_jaccard_c06(a, b, k=4):
    """the legacy WEIGHTED 4-mer Jaccard of the domain comparison (sum min / sum max); nan if no valid window"""
    return c06_kmer_metrics(c06_kmer_counts(a, k)[0], c06_kmer_counts(b, k)[0])[3]


# ---- live-source loader for the regression tests -----------------------------------------------------------
def load_live_functions(path, names, extra_globals=None):
    """Read the named top-level functions (and simple top-level constants they need) out of a live legacy
    script WITHOUT importing or running the script: the function source is cut out with ast and compiled alone.
    Returns {name: function}. Raises FileNotFoundError when the file is not reachable (tests then skip)."""
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    tree = ast.parse(src)
    ns = {"collections": collections}
    ns.update(extra_globals or {})
    wanted = set(names)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), ns)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in wanted:
            exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), ns)
    missing = [n for n in names if n not in ns]
    if missing:
        raise KeyError("not found in %s: %s" % (path, ", ".join(missing)))
    return {n: ns[n] for n in names}
