"""File-level steps (read FASTA / TSV, write the output tables and the run manifest). Used by the CLI and the tests.

Output tables (schema in docs of each function; all tab-separated, NA = not assessable, never 0):
  pair_profiles.tsv        one row per pair and k
  pair_summary.tsv         one row per pair (flags, strata, legacy values, every measure as <measure>_k<k>)
  reference_pairs.tsv      the reference pairs with their split and stratum
  reference_vectors.tsv    the joint reference vectors (one row per reference pair)
  reference_profiles.tsv   quantiles of the calibration split per stratum, class, measure and k
  family_splits.tsv        family -> split
  candidate_rankings.tsv   one row per method, query and candidate
  benchmark_comparison.tsv legacy 4-mer versus multi-k on the held-out test families + the stop-rule decision
  changed_matches.tsv      queries whose top-1 candidate differs from the legacy 4-mer choice
  sixframe_candidates.tsv  protein query versus DNA window
  run_manifest.json        tool version, settings, input and output hashes

No value in these tables establishes orthology.
"""
import gzip
import hashlib
import json
import os
import platform

import numpy as np
import pandas as pd

from .settings import SETTINGS, TOOL_VERSION, SCHEMA_VERSION
from .profiles import ProfileCache, MEASURES
from . import legacy, calibrate, sixframe

PAIR_PROFILE_COLUMNS = ["pair_id", "seq_a", "seq_b", "family", "seq_type", "k", "len_a", "len_b", "length_ratio",
                        "windows_a", "valid_a", "skipped_a", "distinct_a", "windows_b", "valid_b", "skipped_b", "distinct_b",
                        "shared_distinct", "sum_min", "sum_max", "jaccard_set", "jaccard_multiset",
                        "containment_a_in_b", "containment_b_in_a", "containment_set_a_in_b", "containment_set_b_in_a",
                        "k_status", "lowcomp_a", "lowcomp_b", "flags"]
RANKING_COLUMNS = ["method", "query_id", "candidate_id", "rank", "score", "margin_to_next", "ambiguity", "n_candidates",
                   "share_pos", "share_neg", "share_hard", "stratum", "stratum_used", "backoff_level", "calibration",
                   "contrast_used", "rank_stratum_used", "n_pos", "n_neg", "n_hard", "n_dims", "family", "split", "is_true", "flags"]


# ----------------------------------------------------------------------------------------------------- I/O
def read_fasta(path):
    """{id: sequence as written}; id = first word of the header; .gz accepted"""
    op = gzip.open if str(path).endswith(".gz") else open
    seqs, cur = {}, None
    with op(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                cur = line[1:].split()[0]
                if cur in seqs:
                    raise ValueError("duplicate sequence id %s in %s" % (cur, path))
                seqs[cur] = []
            elif cur is not None:
                seqs[cur].append(line)
    return {k: "".join(v) for k, v in seqs.items()}


def read_fastas(paths):
    out = {}
    for p in ([paths] if isinstance(paths, str) else paths):
        for k, v in read_fasta(p).items():
            if k in out and out[k] != v:
                raise ValueError("sequence id %s differs between FASTA files" % k)
            out[k] = v
    return out


def read_tsv(path):
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, comment=None)


def write_tsv(df, path):
    df.to_csv(path, sep="\t", index=False, na_rep="NA", float_format="%.6g", lineterminator="\n")
    return path


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _data_rows(path):
    with open(path, encoding="utf-8") as fh:
        return max(0, sum(1 for _ in fh) - 1)


def write_manifest(out_dir, command, inputs, outputs, settings, input_kind):
    """run_manifest.json; input_kind = 'fixture' or 'user' (a fixture run is never a production result)"""
    man = dict(tool=TOOL_VERSION, schema=SCHEMA_VERSION, command=command, input_kind=input_kind,
               statement="similarity scores only; a score alone does not establish orthology",
               settings={k: (list(v) if isinstance(v, tuple) else v) for k, v in settings.items()},
               inputs=[dict(role=r, path=str(p), sha256=sha256_file(p)) for r, p in inputs if p and os.path.isfile(p)],
               outputs=[dict(file=os.path.basename(p), sha256=sha256_file(p),
                             rows=_data_rows(p)) for p in outputs],
               environment=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__))
    path = os.path.join(out_dir, "run_manifest_%s.json" % command)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(man, fh, indent=1)
    return path


# ------------------------------------------------------------------------------------------- pair tables
def pair_tables(seqs, pairs, settings=None, cache=None):
    """pairs: DataFrame with seq_a, seq_b and optionally pair_id, seq_type, family (or family_a / family_b) and any
    other column (carried into the wide table). Returns (long pair_profiles, wide pair_summary)."""
    s = settings or SETTINGS
    cache = cache or ProfileCache(seqs, s)
    long_rows, wide_rows = [], []
    for rec in pairs.to_dict("records"):
        a, b = rec["seq_a"], rec["seq_b"]
        pid = rec.get("pair_id") or "%s__%s" % (a, b)
        st = rec.get("seq_type") or "protein"
        fam = rec.get("family") or (rec.get("family_a", "") if rec.get("family_a", "") == rec.get("family_b", "")
                                    else "%s|%s" % (rec.get("family_a", ""), rec.get("family_b", "")))
        pr = cache.pair(a, b)
        flags = ";".join(pr.flags) if pr.flags else "none"
        for r in pr.rows:
            d = dict(pair_id=pid, seq_a=a, seq_b=b, family=fam, seq_type=st, len_a=pr.len_a, len_b=pr.len_b,
                     length_ratio=pr.length_ratio, lowcomp_a=pr.lowcomp_a, lowcomp_b=pr.lowcomp_b, flags=flags)
            d.update({k: v for k, v in r.items() if k not in ("containment_min", "containment_max")})
            long_rows.append(d)
        w = dict(rec)
        w.update(pair_id=pid, seq_type=st, family=fam)
        w.update(pr.flat())
        la, lb = legacy.legacy_prepare(seqs[a]), legacy.legacy_prepare(seqs[b])
        w["legacy_j4_distinct_set"] = legacy.legacy_j4_distinct_set(la, lb)
        w["legacy_j4_weighted_c06"] = legacy.legacy_weighted_jaccard_c06(la, lb)
        w["stratum"] = calibrate.stratum_key(calibrate.stratum_parts(st, pr.len_a, pr.len_b, pr.lowcomp_a, pr.lowcomp_b, s))
        wide_rows.append(w)
    long_df = pd.DataFrame(long_rows, columns=PAIR_PROFILE_COLUMNS)
    return long_df, pd.DataFrame(wide_rows)


def _need(df, cols, what):
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise ValueError("%s lacks column(s): %s" % (what, ", ".join(miss)))


# ---------------------------------------------------------------------------------------------- commands
def cmd_profile(fasta, pairs, out, settings=None, input_kind="user"):
    s = settings or SETTINGS
    os.makedirs(out, exist_ok=True)
    seqs = read_fastas(fasta)
    p = read_tsv(pairs)
    _need(p, ["seq_a", "seq_b"], "pairs table")
    long_df, wide = pair_tables(seqs, p, s)
    o1 = write_tsv(long_df, os.path.join(out, "pair_profiles.tsv"))
    o2 = write_tsv(wide, os.path.join(out, "pair_summary.tsv"))
    write_manifest(out, "profile", [("fasta", f) for f in ([fasta] if isinstance(fasta, str) else fasta)] + [("pairs", pairs)],
                   [o1, o2], s, input_kind)
    return long_df, wide


def cmd_legacy_j4(fasta, pairs, out, settings=None, input_kind="user"):
    """only the legacy distinct-set J4 (the one-to-one analysis measure, M136 / W40b), nothing else"""
    s = settings or SETTINGS
    os.makedirs(out, exist_ok=True)
    seqs = read_fastas(fasta)
    p = read_tsv(pairs)
    _need(p, ["seq_a", "seq_b"], "pairs table")
    p["legacy_j4_distinct_set"] = [legacy.legacy_j4_distinct_set(legacy.legacy_prepare(seqs[a]), legacy.legacy_prepare(seqs[b]))
                                   for a, b in zip(p["seq_a"], p["seq_b"])]
    p["mode"] = "legacy_j4_distinct_set (s1_pairs_identity_jaccard.py; unweighted set Jaccard of distinct 4-mers)"
    df = p
    path = os.path.join(out, "legacy_j4.tsv")
    df.to_csv(path, sep="\t", index=False, na_rep="NA", lineterminator="\n")      # full precision on purpose
    write_manifest(out, "legacy-j4", [("fasta", f) for f in ([fasta] if isinstance(fasta, str) else fasta)] + [("pairs", pairs)],
                   [path], s, input_kind)
    return df


def cmd_calibrate(fasta, reference_pairs, out, settings=None, input_kind="user"):
    """reference_pairs columns: seq_a, seq_b, label, label_class (POS / NEG / HARD), family_a, family_b, seq_type,
    evidence; optional pair_id. Splits are assigned by family here (a 'split' column in the input is ignored)."""
    s = settings or SETTINGS
    os.makedirs(out, exist_ok=True)
    seqs = read_fastas(fasta)
    ref = read_tsv(reference_pairs)
    _need(ref, ["seq_a", "seq_b", "label", "label_class", "family_a", "family_b", "seq_type"], "reference pairs table")
    bad = sorted(set(ref["label_class"]) - set(calibrate.CLASSES))
    if bad:
        raise ValueError("label_class must be POS, NEG or HARD; found: %s" % ", ".join(bad))
    splits = calibrate.assign_family_splits(list(ref["family_a"]) + list(ref["family_b"]), s)
    ref["split"] = [calibrate.split_of_pair(a, b, splits) for a, b in zip(ref["family_a"], ref["family_b"])]
    calibrate.check_no_leakage(ref, s)
    if "evidence" not in ref.columns:
        ref["evidence"] = "not stated"
    long_df, wide = pair_tables(seqs, ref, s)
    ref_out = wide[["pair_id", "seq_a", "seq_b", "label", "label_class", "family_a", "family_b", "seq_type",
                    "evidence", "split", "stratum", "flags"]]
    vec_cols = ["pair_id", "label", "label_class", "family", "split", "seq_type", "stratum", "flags",
                "legacy_j4_distinct_set", "legacy_j4_weighted_c06"] + \
               ["%s_k%d" % (m, k) for m in MEASURES for k in s["ks"]]
    vectors = wide[vec_cols]
    prof = calibrate.reference_profiles(vectors, dict(s, _version=TOOL_VERSION))
    fs = pd.DataFrame(sorted(splits.items()), columns=["family", "split"])
    outs = [write_tsv(ref_out, os.path.join(out, "reference_pairs.tsv")),
            write_tsv(vectors, os.path.join(out, "reference_vectors.tsv")),
            write_tsv(prof, os.path.join(out, "reference_profiles.tsv")),
            write_tsv(fs, os.path.join(out, "family_splits.tsv")),
            write_tsv(long_df, os.path.join(out, "pair_profiles_reference.tsv"))]
    write_manifest(out, "calibrate", [("fasta", f) for f in ([fasta] if isinstance(fasta, str) else fasta)] +
                   [("reference_pairs", reference_pairs)], outs, s, input_kind)
    return dict(reference_pairs=ref_out, vectors=vectors, profiles=prof, splits=splits)


def load_reference(reference_dir, settings=None):
    """(Reference object, vectors table, {family: split}) from a directory written by cmd_calibrate"""
    s = settings or SETTINGS
    v = pd.read_csv(os.path.join(reference_dir, "reference_vectors.tsv"), sep="\t", na_values=["NA"], keep_default_na=False)
    fs = read_tsv(os.path.join(reference_dir, "family_splits.tsv"))
    return calibrate.Reference(v, s), v, dict(zip(fs["family"], fs["split"]))


def cmd_rank(fasta, candidates, reference_dir, out, settings=None, input_kind="user"):
    """candidates columns: query_id, candidate_id; optional family (of the query), seq_type, is_true (0 / 1).
    With is_true and family present the benchmark and the stop-rule decision are written too."""
    s = settings or SETTINGS
    os.makedirs(out, exist_ok=True)
    seqs = read_fastas(fasta)
    cand = read_tsv(candidates)
    _need(cand, ["query_id", "candidate_id"], "candidates table")
    ref, vectors, splits = load_reference(reference_dir, s)
    cand = cand.assign(seq_a=cand["query_id"], seq_b=cand["candidate_id"],
                       pair_id=cand["query_id"] + "__" + cand["candidate_id"])
    if "family" not in cand.columns:
        cand["family"] = ""
    cand["split"] = [splits.get(f, "unassigned") for f in cand["family"]]
    long_df, wide = pair_tables(seqs, cand, s)
    scores = calibrate.method_scores(wide, ref, s)
    rk = calibrate.rank_candidates(scores, s)
    for c in RANKING_COLUMNS:
        if c not in rk.columns:
            rk[c] = ""
    rk = rk.sort_values(["method", "query_id", "rank", "candidate_id"], kind="mergesort")
    outs = [write_tsv(rk[RANKING_COLUMNS], os.path.join(out, "candidate_rankings.tsv")),
            write_tsv(calibrate.changed_matches(rk), os.path.join(out, "changed_matches.tsv")),
            write_tsv(long_df, os.path.join(out, "pair_profiles_candidates.tsv"))]
    res = dict(rankings=rk, changed=calibrate.changed_matches(rk))
    if "is_true" in cand.columns and (cand["family"] != "").any():
        ref_scores = calibrate.method_scores(vectors.assign(query_id="", candidate_id=""), ref, s)
        bench, decision = calibrate.benchmark(rk, ref_scores, s)
        outs.append(write_tsv(bench, os.path.join(out, "benchmark_comparison.tsv")))
        res.update(benchmark=bench, decision=decision, ref_scores=ref_scores)
    write_manifest(out, "rank", [("fasta", f) for f in ([fasta] if isinstance(fasta, str) else fasta)] +
                   [("candidates", candidates), ("reference_vectors", os.path.join(reference_dir, "reference_vectors.tsv"))],
                   outs, s, input_kind)
    return res


def cmd_sixframe(queries, dna, out, cases=None, settings=None, input_kind="user"):
    """every query protein against every DNA window, or only the (query_id, window_id) rows of the cases table"""
    s = settings or SETTINGS
    os.makedirs(out, exist_ok=True)
    q, w = read_fastas(queries), read_fastas(dna)
    if cases:
        c = read_tsv(cases)
        _need(c, ["query_id", "window_id"], "cases table")
        todo = list(zip(c["query_id"], c["window_id"], c["case_id"] if "case_id" in c.columns else [""] * len(c)))
    else:
        todo = [(a, b, "") for a in q for b in w]
    rows = []
    for qi, wi, case in todo:
        for r in sixframe.score_query_vs_window(qi, q[qi], wi, w[wi], s):
            rows.append(dict(case_id=case, **r))
    df = pd.DataFrame(rows)
    path = write_tsv(df, os.path.join(out, "sixframe_candidates.tsv"))
    write_manifest(out, "sixframe", [("queries", queries), ("dna", dna), ("cases", cases)], [path], s, input_kind)
    return df
