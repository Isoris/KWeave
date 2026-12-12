"""Extended panels root (coordinator request of 1 Dec 2026, lane L41): ADDITIONAL reference-side word panels beside the
L09 cohort list, for the stream counter and the cohort driver. Lane glue; no read is touched here, the engine is not changed.

The stream counter (fc07c_stream_count.py) counts ONE sorted word list. Additional panels are therefore carried by a NEW
panels root that holds the merged list and the roles of every word:
  <new root>\\UNION_words.npy        sorted unique words = L09 union + the words of the extra panels
  <new root>\\WORD_ROLES.pkl         the L09 rows (re-indexed) + one row per word and extra panel, with family = panel id,
                                    word_class = <panel id>|Gar_words / <panel id>|Mac_only_words, role family_panel, and the
                                    columns panel_set, panel_dir, n_classes_with_word, shared_with_classes
  <new root>\\PANEL_OVERLAP.tsv      every pair of word classes that share words (number shared, sizes, kind)
  <new root>\\PANELS_manifest.json   base root + its union hash, the extra panels with the result of their load checks,
                                    the new union hash; EXTRA_PANELS.json = where each panel's targets / genes / cache are
The L09 panels folder is never written (the stored 30-fish arrays are indexed on it). A word that occurs in more than one
panel is ONE word of the union: it is counted once in the reads, and that count enters the sums of EACH panel that holds it
(one row per panel in the roles); the rows are flagged (n_classes_with_word > 1) and the pairs are in PANEL_OVERLAP.tsv.

Load check of an extra panel folder (refusal = PanelSpecificityError; nothing is written):
  run_manifest.json   reference_sha256 = the approved v1.0.2 hash; k = 31; background = 'own'; haplotype prefixes as L09
  GAR_WORDS.tsv.gz / MAC_ONLY_WORDS.tsv.gz (kmer_int, multiplicity) against marker_candidates.tsv of the same folder:
      the L09 panel rule (RULE_TEXT): Gar words = status ACCEPT, ref_in_target@Gar > 0, off_target@Gar = 0, multiplicity =
      ref_in_target@Gar; Mac-only words = ACCEPT, ref_in_target@Gar = 0, ref_in_target@Mac > 0, multiplicity =
      ref_in_target@Mac. Every declared word must satisfy the rule, every word that satisfies it must be declared.
  L41_INFO.json       word numbers equal the tables; a `panel_rule` key, when present, must name this rule.
What the rule is NOT: a Gar word may occur in the Mac haplotype (inside or outside the targets); "unique in the whole
genome, both haplotypes" is reported per panel as numbers (n_gar_words_with_Mac_occurrence, ..._Mac_offtarget), not required.

  python fc07e_mapq_bins.py extend --base-root <L09 panels> --extra-panels <folder or root>[,<...>] --panels-root <NEW root>
"""
from __future__ import annotations

# ##########################################################################################################################
# MRB063 - METHOD UNDER REVIEW (re-verify of 12 Dec 2026, N17; METHOD_REVIEW_BACKLOG.tsv): FAMILY MEMBERSHIP BY LABEL.
# gene_body_intervals (about line 310: `g[(g.fam == pid) & (g.hap == "Gar")]`) takes the gene bodies of an extra panel by
# equality of the gene table's `fam` label with the panel id. This is a name-based grouping: it decides which gene
# intervals enter the region list. Logic and numbers unchanged in this fix round; the id-keyed route is
# nkmer.membership.load_family_membership (registered table).
# ##########################################################################################################################
import warnings as _warnings
_MRB063 = ("family membership by label: MRB063, method under review (fc07f_panel_extension.py gene_body_intervals: gene bodies "
           "of an extra panel selected by equality of the gene table's fam label)")
_warnings.warn(_MRB063, UserWarning, stacklevel=1)
print("WARNING " + _MRB063, file=__import__("sys").stderr)

import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
for _p in (HERE, os.path.dirname(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from nkmer import core  # noqa: E402

K = 31
RULE_ID = "L09_panel_rule_background_own"
RULE_TEXT = ("discover() background own; Gar words = status ACCEPT, ref_in_target@Gar > 0, off_target@Gar = 0; multiplicity = "
             "ref_in_target@Gar; Mac-only words = ACCEPT, ref_in_target@Gar = 0, ref_in_target@Mac > 0; multiplicity = ref_in_target@Mac")
WORD_FILES = {"Gar_words": "GAR_WORDS.tsv.gz", "Mac_only_words": "MAC_ONLY_WORDS.tsv.gz"}
INFO_FILES = ("L41_INFO.json", "PANEL_INFO.json")
CAND_COLS = ["kmer", "gc_count", "anchor_target", "anchor_pos0", "ref_in_target@Gar", "off_target@Gar", "ref_in_target@Mac",
             "off_target@Mac", "status"]
BASE_SET = "L09_cohort"


class PanelSpecificityError(ValueError):
    pass


def find_panels(paths):
    """paths: panel folders (hold GAR_WORDS.tsv.gz) or roots of panel folders. Returns (panel folders, folders of a root
    that are not complete panels: no word table or no info file)."""
    panels, incomplete = [], []
    for p in paths:
        p = os.path.abspath(p)
        if not os.path.isdir(p):
            raise FileNotFoundError(f"extra panel path not found: {p}")
        if os.path.exists(os.path.join(p, WORD_FILES["Gar_words"])):
            panels.append(p)
            continue
        for sub in sorted(os.listdir(p)):
            d = os.path.join(p, sub)
            if not os.path.isdir(d):
                continue
            ok = all(os.path.exists(os.path.join(d, f)) for f in WORD_FILES.values()) and any(os.path.exists(os.path.join(d, f)) for f in INFO_FILES)
            (panels if ok else incomplete).append(d)
    ids = [os.path.basename(p) for p in panels]
    if len(set(ids)) != len(ids):
        raise ValueError(f"two extra panel folders carry the same name: {sorted(x for x in set(ids) if ids.count(x) > 1)}")
    return panels, incomplete


def _info(d):
    for f in INFO_FILES:
        p = os.path.join(d, f)
        if os.path.exists(p):
            with open(p) as fh:
                return json.load(fh), f
    raise PanelSpecificityError(f"{d}: no {' / '.join(INFO_FILES)} (the panel is not complete)")


def _words(d, name):
    t = pd.read_csv(os.path.join(d, WORD_FILES[name]), sep="\t", dtype={"kmer_int": "uint64", "multiplicity": "int64"})
    if list(t.columns[:2]) != ["kmer_int", "multiplicity"]:
        raise PanelSpecificityError(f"{d}\\{WORD_FILES[name]}: columns must be kmer_int, multiplicity")
    if t.kmer_int.duplicated().any():
        raise PanelSpecificityError(f"{d}\\{WORD_FILES[name]}: {int(t.kmer_int.duplicated().sum())} repeated words")
    return t


def load_extra_panel(d, approved_sha256, haplotypes, k=K, panel_set="extra"):
    """One extra panel folder -> (roles rows DataFrame, check dict). Raises PanelSpecificityError on any mismatch between
    what the folder declares and its own candidate table / manifest (see the module text)."""
    d = os.path.abspath(d)
    pid = os.path.basename(d)
    mp = os.path.join(d, "run_manifest.json")
    if not os.path.exists(mp):
        raise PanelSpecificityError(f"{pid}: no run_manifest.json (written by Catalogue.write): the panel is not bound to a reference")
    with open(mp) as fh:
        man = json.load(fh)
    bad = []
    if (man.get("reference_sha256") or "").lower() != str(approved_sha256).lower():
        bad.append(f"reference_sha256 {str(man.get('reference_sha256'))[:16]}... is not the approved {str(approved_sha256)[:16]}...")
    if int(man.get("k", -1)) != int(k):
        bad.append(f"k = {man.get('k')} (expected {k})")
    if man.get("background") != "own":
        bad.append(f"background = {man.get('background')!r} (the rule needs 'own')")
    if dict(man.get("haplotypes") or {}) != dict(haplotypes):
        bad.append(f"haplotypes {man.get('haplotypes')} (expected {dict(haplotypes)})")
    info, info_file = _info(d)
    declared_rule = info.get("panel_rule", man.get("panel_rule"))
    if declared_rule is not None and declared_rule not in (RULE_ID, RULE_TEXT):
        bad.append(f"declared panel_rule {str(declared_rule)[:80]!r} is not the rule this loader checks ({RULE_ID})")
    if bad:
        raise PanelSpecificityError(f"{pid}: " + "; ".join(bad) + ": REFUSED")
    words = {n: _words(d, n) for n in WORD_FILES}
    both = np.intersect1d(words["Gar_words"].kmer_int.to_numpy(), words["Mac_only_words"].kmer_int.to_numpy())
    if both.size:
        raise PanelSpecificityError(f"{pid}: {both.size:,} words are in the Gar table and in the Mac-only table: REFUSED")
    for n, key in (("Gar_words", "n_words_Gar_words"), ("Mac_only_words", "n_words_Mac_only_words")):
        if key in info and int(info[key]) != len(words[n]):
            raise PanelSpecificityError(f"{pid}: {info_file} declares {info[key]:,} {n}, the table holds {len(words[n]):,}: REFUSED")
    cp = os.path.join(d, "marker_candidates.tsv")
    if not os.path.exists(cp):
        raise PanelSpecificityError(f"{pid}: no marker_candidates.tsv: the declared words cannot be checked against the rule: REFUSED")
    parts = []
    for ch in pd.read_csv(cp, sep="\t", usecols=CAND_COLS, chunksize=200_000, dtype={"kmer": str, "anchor_target": str, "status": str}):
        ch = ch[(ch["ref_in_target@Gar"] > 0) | (ch["ref_in_target@Mac"] > 0) | (ch.status == "ACCEPT")]
        ch = ch.assign(kmer_int=core.kmers_from_strings(ch.kmer.tolist(), k).astype(np.uint64)).drop(columns=["kmer"])
        parts.append(ch)
    cand = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=CAND_COLS[1:] + ["kmer_int"])
    if cand.kmer_int.duplicated().any():
        raise PanelSpecificityError(f"{pid}: marker_candidates.tsv holds {int(cand.kmer_int.duplicated().sum()):,} repeated words: REFUSED")
    cand = cand.set_index("kmer_int")
    acc = cand.status == "ACCEPT"
    rule = {"Gar_words": (acc & (cand["ref_in_target@Gar"] > 0) & (cand["off_target@Gar"] == 0), "ref_in_target@Gar"),
            "Mac_only_words": (acc & (cand["ref_in_target@Gar"] == 0) & (cand["ref_in_target@Mac"] > 0), "ref_in_target@Mac")}
    anc = pd.factorize(cand.anchor_target)[0].astype(np.int64) * 10_000_000 + cand.anchor_pos0.to_numpy(np.int64)
    pos = pd.Series(anc, index=cand.index)
    n_copies = {"Gar_words": info.get("n_gar"), "Mac_only_words": info.get("n_mac")}
    unit = {"Gar_words": "Gar assembled copy", "Mac_only_words": "Mac assembled copy"}
    rows, check, problems = [], dict(panel=pid, folder=d, rule=RULE_ID, reference_sha256=man.get("reference_sha256"),
                                     panel_version=info.get("panel_version", man.get("panel_version", ""))), []
    for n, t in words.items():
        sel, mcol = rule[n]
        want = cand.index[sel.to_numpy()]
        have = t.kmer_int.to_numpy()
        not_rule = np.setdiff1d(have, want.to_numpy())
        missing = np.setdiff1d(want.to_numpy(), have)
        ok = t[t.kmer_int.isin(want)]
        mult_bad = int((cand.loc[ok.kmer_int, mcol].to_numpy() != ok.multiplicity.to_numpy()).sum()) if len(ok) else 0
        check[f"n_{n}"] = int(len(t))
        if not_rule.size or missing.size or mult_bad:
            problems.append(f"{n}: {not_rule.size:,} declared words do not satisfy the rule, {missing.size:,} words that satisfy it are "
                            f"not declared, {mult_bad:,} multiplicities differ from {mcol}")
            continue
        if n_copies[n] is None:
            problems.append(f"{n}: {info_file} gives no number of assembled copies ({'n_gar' if n == 'Gar_words' else 'n_mac'})")
            continue
        c = cand.loc[t.kmer_int]
        if n == "Gar_words":
            check["n_gar_words_with_Mac_occurrence"] = int(((c["ref_in_target@Mac"] > 0) | (c["off_target@Mac"] > 0)).sum())
            check["n_gar_words_with_Mac_offtarget"] = int((c["off_target@Mac"] > 0).sum())
        else:
            check["n_mac_only_words_with_Mac_offtarget"] = int((c["off_target@Mac"] > 0).sum())
        rows.append(pd.DataFrame(dict(kmer_int=t.kmer_int.to_numpy(np.uint64), word_class=f"{pid}|{n}", family=pid,
                                      multiplicity=t.multiplicity.to_numpy(np.int64), gc_count=c.gc_count.to_numpy(np.int64),
                                      pos0=pos.loc[t.kmer_int].to_numpy(np.int64), n_units=int(n_copies[n]), unit=unit[n],
                                      role="family_panel", panel_version=str(check["panel_version"]), group="",
                                      panel_set=panel_set, panel_dir=d)))
    if problems:
        raise PanelSpecificityError(f"{pid}: the word tables do not match the declared rule ({RULE_ID}): " + "; ".join(problems) + ": REFUSED")
    check["checked"] = "manifest (reference, k, background, haplotypes), word numbers, every word against marker_candidates.tsv"
    return pd.concat(rows, ignore_index=True), check


def overlap(roles):
    """Words in more than one word class (family panels, control sets, NEG- words). Returns (pair table, per-row
    n_classes_with_word, per-row shared_with_classes)."""
    use = roles.role.isin(["family_panel", "control", "NEG"]).to_numpy()
    sub = roles.loc[use, ["kmer_int", "word_class", "role", "family"]].drop_duplicates(["kmer_int", "word_class"])
    n = sub.groupby("kmer_int").word_class.transform("size")
    sh = sub[n > 1]
    size = sub.groupby("word_class").size()
    if len(sh):
        m = sh.merge(sh, on="kmer_int", suffixes=("_a", "_b"))
        m = m[m.word_class_a < m.word_class_b]
        P = m.groupby(["word_class_a", "word_class_b", "role_a", "role_b", "family_a", "family_b"]).size().reset_index(name="n_shared_words")
        P["n_words_a"] = size.reindex(P.word_class_a).to_numpy()
        P["n_words_b"] = size.reindex(P.word_class_b).to_numpy()
        P["share_of_a"] = P.n_shared_words / P.n_words_a
        P["share_of_b"] = P.n_shared_words / P.n_words_b
        P["kind"] = np.where((P.role_a == "control") & (P.role_b == "control"), "control sets (one is a subset of the other by design)",
                             np.where(P.family_a == P.family_b, "two word classes of one family", "two families / panels"))
        lab = sh.groupby("kmer_int").word_class.agg(lambda s: ";".join(sorted(s)))
    else:
        P = pd.DataFrame(columns=["word_class_a", "word_class_b", "role_a", "role_b", "family_a", "family_b", "n_shared_words",
                                  "n_words_a", "n_words_b", "share_of_a", "share_of_b", "kind"])
        lab = pd.Series(dtype=object)
    cnt = sub.groupby("kmer_int").size()
    ncls = cnt.reindex(roles.kmer_int).fillna(1).to_numpy(np.int64)
    shared = lab.reindex(roles.kmer_int).fillna("").to_numpy(object)
    return P, ncls, shared


def extend_root(base_root, extra_paths, new_root, approved_sha256, haplotypes, panel_set="extra", expected=None, allow_missing=False,
                sources=None, log=print):
    """Build the extended panels root (see the module text). expected: panel ids that must be present (e.g. the fam column
    of the gene table); a missing one stops the step unless allow_missing. sources: {key: path} recorded for the bed step
    (targets_root, genes_table, cache). Returns the manifest dict. Idempotent: an existing root with the same union hash
    and the same panels is left as it is; an existing root with another content is REFUSED (stores may be indexed on it)."""
    base_root, new_root = os.path.abspath(base_root), os.path.abspath(new_root)
    if os.path.normcase(base_root) == os.path.normcase(new_root):
        raise ValueError("REFUSED: the extended panels root must be a NEW folder (the base panels folder is never written)")
    panels, incomplete = find_panels(extra_paths)
    ids = [os.path.basename(p) for p in panels]
    missing = sorted(set(expected or []) - set(ids))
    if missing and not allow_missing:
        raise PanelSpecificityError(f"{len(missing)} expected panels are not built: {', '.join(missing)} (incomplete folders: "
                                    f"{[os.path.basename(x) for x in incomplete]}); the author asked for ALL families: build them, or "
                                    "pass --allow-missing and report the list")
    t0 = time.time()
    base_union = np.load(os.path.join(base_root, "UNION_words.npy")).astype(np.uint64)
    base_roles = pd.read_pickle(os.path.join(base_root, "WORD_ROLES.pkl"))
    base_hash = core.kmer_set_hash(base_union, K)
    clash = sorted(set(ids) & set(base_roles.family.unique()))
    if clash:
        raise ValueError(f"REFUSED: extra panel ids already used as a family of the base root: {clash}")
    rows, checks = [base_roles.assign(panel_set=BASE_SET, panel_dir="")], []
    for p in panels:                      # every panel is checked before anything is written
        r, c = load_extra_panel(p, approved_sha256, haplotypes, K, panel_set)
        rows.append(r)
        checks.append(c)
        log(f"extra panel {c['panel']}: {c['n_Gar_words']:,} Gar words, {c['n_Mac_only_words']:,} Mac-only words; load check passed")
    roles = pd.concat(rows, ignore_index=True)
    roles["group"] = roles["group"].fillna("")
    union = np.unique(np.concatenate([roles.kmer_int.to_numpy(np.uint64), base_union]))     # every base word stays in the list
    roles["union_index"] = np.searchsorted(union, roles.kmer_int.to_numpy(np.uint64))
    P, ncls, shared = overlap(roles)
    roles["n_classes_with_word"] = ncls
    roles["shared_with_classes"] = shared
    new_hash = core.kmer_set_hash(union, K)
    man = dict(kind="extended panels root", base_root=base_root, base_union_hash=base_hash, base_union_words=int(base_union.size),
               union_words=int(union.size), union_hash=new_hash, n_words_added=int(union.size - base_union.size),
               sha256=str(approved_sha256), panel_set=panel_set, panel_rule=RULE_TEXT, panel_rule_id=RULE_ID,
               extra_panels=checks, expected_panels_missing=missing, incomplete_folders=incomplete,
               overlap_pairs=int(len(P)), overlap_pairs_between_panels=int((P.kind == "two families / panels").sum()) if len(P) else 0,
               n_words_in_more_than_one_class=int((roles.drop_duplicates("kmer_int").n_classes_with_word > 1).sum()),
               counting="a word of several panels is one word of the union: counted once in the reads, its count enters the sums of every "
                        "panel that holds it; flagged in WORD_ROLES (n_classes_with_word, shared_with_classes) and PANEL_OVERLAP.tsv",
               built=time.strftime("%Y-%m-%d %H:%M:%S"), seconds=round(time.time() - t0, 1))
    mp = os.path.join(new_root, "PANELS_manifest.json")
    if os.path.exists(os.path.join(new_root, "UNION_words.npy")):
        try:
            with open(mp) as fh:
                old = json.load(fh)
        except (OSError, ValueError):
            old = {}
        if old.get("union_hash") == new_hash and [c["panel"] for c in old.get("extra_panels", [])] == ids:
            log(f"extended panels root already built with the same words ({union.size:,}): left as it is")
            return old
        raise ValueError(f"REFUSED: {new_root} already holds another word list (stores may be indexed on it): give a new --panels-root")
    os.makedirs(new_root, exist_ok=True)
    kw = dict(sep="\t", index=False, lineterminator="\n")
    P.to_csv(os.path.join(new_root, "PANEL_OVERLAP.tsv"), **kw)
    roles.drop(columns=["kmer_int"]).groupby(["panel_set", "role", "family", "word_class"]).agg(
        n_words=("union_index", "size"), n_words_in_other_classes=("n_classes_with_word", lambda s: int((s > 1).sum()))).reset_index().to_csv(
        os.path.join(new_root, "WORD_ROLES_summary.tsv"), **kw)
    roles.to_pickle(os.path.join(new_root, "WORD_ROLES.pkl"))
    src = dict(sources or {})
    src["panels"] = {os.path.basename(p): p for p in panels}
    for name, obj in (("EXTRA_PANELS.json", src), ("PANELS_manifest.json.tmp", man)):
        with open(os.path.join(new_root, name), "w") as fh:
            json.dump(obj, fh, indent=1, default=str)
    np.save(os.path.join(new_root, "UNION_words.npy"), union)       # the word list, then the manifest = the checkpoint
    os.replace(mp + ".tmp", mp)
    log(f"extended root: {union.size:,} words ({union.size - base_union.size:,} added), {len(P)} overlapping class pairs -> {new_root}")
    return man


# ------------------------------------------------------------------------------------------------ regions of the extra panels
def gene_body_intervals(pid, genes_table=None, targets_tsv=None, gar_prefix="C_gar_"):
    """Gar gene bodies of one extra panel: from the gene table (fam, hap, chrom, start0, end) when given, else the span of
    the upper-case segments of each copy in targets_<panel>.tsv (level:copy). Returns ([(contig, start0, end)], source)."""
    if genes_table and os.path.exists(genes_table):
        g = pd.read_csv(genes_table, sep="\t")
        g = g[(g.fam == pid) & (g.hap == "Gar")]
        if len(g):
            return [(r.chrom, int(r.start0), int(r.end)) for r in g.itertuples()], "gene table"
    if targets_tsv and os.path.exists(targets_tsv):
        t = pd.read_csv(targets_tsv, sep="\t")
        t = t[t.contig.astype(str).str.startswith(gar_prefix)]
        g = t.groupby(["level:copy", "contig"]).agg(s=("start0", "min"), e=("end", "max")).reset_index()
        return [(r.contig, int(r.s), int(r.e)) for r in g.itertuples()], "span of the upper-case segments per copy (targets table)"
    return [], "NOT AVAILABLE (no gene table, no targets table)"


def candidate_word_intervals(targets_tsv, reference, cache_dirs, reference_sha256, merge_points, pad=1000, gar_prefix="C_gar_", k=K):
    """Every Gar occurrence of a candidate word of the panel's targets, +- pad, from an existing reference cache (read-only:
    nothing is scanned). Returns (intervals, state text). State 'not available' when the targets table or the cached
    positions do not exist yet (the gene bodies are then the panel's only regions)."""
    from nkmer.cache import CountStore
    if not (targets_tsv and os.path.exists(targets_tsv)):
        return [], "NOT AVAILABLE: no targets table"
    fai = core.read_fai(reference)
    t = pd.read_csv(targets_tsv, sep="\t")
    ks = np.unique(np.concatenate([np.unique(core.kmers_of(core.fetch(reference, fai, r.contig, int(r.start0), int(r.end)), k)[0])
                                   for r in t.itertuples()])) if len(t) else np.zeros(0, np.uint64)
    for cd in cache_dirs:
        if not (cd and os.path.isdir(os.path.join(cd, "reference"))):
            continue
        try:
            store = CountStore(cd, "reference", reference_sha256, k, os.path.basename(reference))
        except Exception as e:  # noqa: BLE001
            continue
        if not store.manifest.get("batches"):
            continue
        counts, _u = store.lookup(ks, False)
        if (counts < 0).any():
            continue
        _hi, hc, hp = store.hits(ks)
        names = np.array([str(c) for c in store.manifest["contigs"]], dtype=object)
        gar = np.array([n.startswith(gar_prefix) for n in names])[hc]
        return merge_points(hc[gar], hp[gar], names, k, pad), f"{int(gar.sum()):,} Gar occurrences of {ks.size:,} candidate words (cache {cd})"
    return [], f"NOT AVAILABLE: the {ks.size:,} candidate words are not all in a reference cache ({[c for c in cache_dirs if c]}); nothing is scanned here"
