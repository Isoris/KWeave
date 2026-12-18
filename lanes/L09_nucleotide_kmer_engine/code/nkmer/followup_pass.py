"""The counting pass of the default follow-up, packaged as one call: the engine behind `nkmer_cli.py followup`
(lane WL142, 18 Dec 2026).

`dosage` writes the result states; it does NOT count tiling words or keep records (it has no target coordinates of the
flanks and reads each read set once for the panel). Its triggered rows are therefore listed in
FOLLOWUP_not_followed.tsv with the reason {missing runtime dependency}. This module closes that step:

  1. plan     followup.followup_plan: single-copy tiling words every `step` bp over each target span +- `pad`
              (reference side: the reference is scanned once to keep words that occur exactly once) and the regions
              whose records are kept.
  2. pass     ONE pass over the reads of each fish: every record (drop flags 0x900, as count_words_in_records) adds to
              the tiling-word counts; placed records that overlap a plan region are kept in memory for the junction
              search. FASTA / FASTQ reads have no placement: their tiling words are counted, no record is kept
              (the rows are then 'profile only', named in not_followed).
  3. follow   followup.default_followup on the stored state rows: trigger rule, tile profile, strict runs, intervals,
              chance check, depth guard, junction words, junction tier, CC-aware report.
Control depth per fish: the control_depth column of the state rows (one value per fish), or a table given by the
caller (sample, control_depth). A fish without one is not followed (named, never guessed).
The junction words are counted in the kept records: the read set is not read a second time.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import followup as FU
from . import report as RP
from .settings import Settings

PLAN_FILES = dict(words="FOLLOWUP_plan_tiling_words.tsv", tiles="FOLLOWUP_plan_tiles.tsv", spans="FOLLOWUP_plan_spans.tsv")
KW = dict(sep="\t", index=False, lineterminator="\n", na_rep="NA")


def _placed_in(regions):
    by = {}
    for c, s, e in regions:
        by.setdefault(str(c), []).append((int(s), int(e)))

    def inside(r):
        if isinstance(r, (bytes, str)) or r[2] < 0:
            return False
        iv = by.get(r[1])
        if not iv:
            return False
        a, b = r[2], r.end if hasattr(r, "end") else r[2] + sum(n for op, n in r[4] if op in "MDN=X")
        return any(a < e and b > s for s, e in iv)
    return inside


def counting_pass(records, plan, k=FU.K, drop_flags=0x900):
    """One pass over `records` (bamio.Rec tuples or plain sequences). Returns (tile counts aligned to plan['words'],
    kept records list, dict(records_read, records_kept, placed))."""
    keep, inside = [], _placed_in(plan["regions"])
    st = dict(records_read=0, records_kept=0, placed=False)

    def gen():
        for r in records:
            st["records_read"] += 1
            if not isinstance(r, (bytes, str)):
                st["placed"] = True
                if not (r[0] & drop_flags) and inside(r):
                    keep.append(r)
            yield r
    counts = FU.count_words_in_records(gen(), plan["words"].kmer_int.to_numpy(np.uint64), k, drop_flags=drop_flags)
    st["records_kept"] = len(keep)
    return counts, keep, st


def run_followup(states, targets, reference, sources, out_dir, control_depth=None, pedigree=None, pad=300_000, step=200,
                 per_tile=3, k=FU.K, threads=2, max_flagged_share=FU.MAX_FLAGGED_SHARE, exclude_kmers=None, log=print):
    """states: state rows (RESULT_STATE_per_fish_x_target.tsv of `dosage` / `states`; path or table). targets: target,
    contig, start0, end (assembled copies / intervals; path or table). sources: {sample: callable() -> iterable of
    records or sequences}. control_depth: {sample: depth} or None (then the control_depth column of the states).
    Writes every follow-up table (report.FILE_NAMES names), the plan tables and FOLLOWUP_pass_summary.tsv into out_dir.
    Returns dict of tables."""
    say = log or (lambda *_a: None)
    S = pd.read_csv(states, sep="\t", comment="#") if isinstance(states, (str, os.PathLike)) else states.copy()
    T = pd.read_csv(targets, sep="\t", comment="#") if isinstance(targets, (str, os.PathLike)) else targets.copy()
    for need, d, what in ((("sample", "target", "result_state", "dosage_estimate"), S, "state rows"),
                          (("target", "contig", "start0", "end"), T, "target intervals")):
        miss = [c for c in need if c not in d.columns]
        if miss:
            raise ValueError(f"{what}: columns {miss} missing (needs {list(need)})")
    T = T[T.target.isin(set(S.target))]
    if not len(T):
        raise ValueError("no target of the state rows has an interval in the target table: nothing to plan")
    os.makedirs(out_dir, exist_ok=True)
    say(f"plan: {T.target.nunique()} target(s), pad {pad:,} bp, tile {step} bp, <= {per_tile} single-copy words per tile")
    plan = FU.followup_plan(T[["target", "contig", "start0", "end"]], reference, FU.reference_counter(reference, k, threads=threads),
                            pad=pad, k=k, step=step, per_tile=per_tile, exclude_kmers=exclude_kmers)
    for key, name in PLAN_FILES.items():
        plan[key].to_csv(os.path.join(out_dir, name), **KW)
    say(f"plan: {len(plan['words']):,} tiling words, {len(plan['regions'])} region(s)")
    if control_depth is None:
        if "control_depth" not in S.columns:
            raise ValueError("no control depth: the state rows have no control_depth column; give a table (sample, control_depth)")
        cdt = S.groupby("sample").control_depth.agg(lambda x: x.dropna().unique().tolist())
        multi = cdt[cdt.map(len) > 1]
        if len(multi):
            raise ValueError(f"state rows give {len(multi.iloc[0])} control depths for fish {multi.index[0]} (several policies?): "
                             "select one policy or give a control-depth table")
        control_depth = {s: v[0] for s, v in cdt.items() if v}
    tile_counts, records, summary = {}, {}, []
    for sample, src in sources.items():
        if sample not in set(S["sample"]):
            summary.append(dict(sample=sample, records_read=0, records_kept=0, placement="", note="fish not in the state rows: not counted"))
            continue
        c, keep, st = counting_pass(src(), plan, k)
        tile_counts[sample], records[sample] = c, keep
        summary.append(dict(sample=sample, records_read=st["records_read"], records_kept=st["records_kept"],
                            placement="placed records" if st["placed"] else "sequences only (no placement: no record kept)",
                            tiling_words=len(c), tiling_words_found=int((c > 0).sum()),
                            control_depth=control_depth.get(sample, np.nan), note=""))
        say(f"{sample}: {st['records_read']:,} records read, {st['records_kept']:,} kept, {int((c > 0).sum()):,} of {len(c):,} tiling words found")
    # WL142 verify fix (4): a read set with zero records, or a fish whose control depth is under the testability minimum,
    # is never counted as data ("missing read as absence"): not followed, with the reason
    min_depth = float(Settings().min_control_depth)
    read_n = {r["sample"]: r.get("records_read", 0) for r in summary}
    skip = {}
    for s in list(tile_counts):
        d = float(control_depth[s]) if s in control_depth and control_depth[s] is not None else np.nan
        if not read_n.get(s, 0):
            skip[s] = "no reads: the read set gave 0 records {missing runtime dependency}"
        elif not np.isfinite(d):
            skip[s] = "no control depth for this fish {missing runtime dependency}"
        elif d < min_depth:
            skip[s] = f"NOT_TESTABLE: control depth {d:.3g} under the testability minimum {min_depth:g}"
    no_depth = list(skip)
    for s in no_depth:
        tile_counts.pop(s)
        records.pop(s)
        for r in summary:
            if r["sample"] == s:
                r["note"] = f"not followed: {skip[s]}"
    ped = RP.read_pedigree(pedigree)
    ti = {(r.target, r.contig): [] for r in T.itertuples()}
    for r in T.itertuples():
        ti[(r.target, r.contig)].append((int(r.start0), int(r.end)))
    f = FU.default_followup(S, plan, tile_counts, records, {s: float(v) for s, v in control_depth.items() if s in tile_counts},
                            reference, pedigree=ped, k=k, target_intervals=ti, max_flagged_share=max_flagged_share)
    nf = f["not_followed"]
    if len(nf) and skip:
        hit = nf["sample"].isin(list(skip))
        nf.loc[hit, "reason"] = nf.loc[hit, "sample"].map(skip)
        f["not_followed"] = nf
    extra = [dict(sample=x.sample, target=x.target, result_state=x.result_state, followed="not followed",
                  reason=(skip[x.sample] if x.sample in skip
                          else "no read set given for this fish {missing runtime dependency}"))
             for x in f["triggers"][f["triggers"].trigger].itertuples()
             if x.sample not in tile_counts and not (len(nf) and ((nf["sample"] == x.sample) & (nf.target == x.target)).any())]
    if extra:
        f["not_followed"] = pd.concat([nf, pd.DataFrame(extra)], ignore_index=True)
    f["summary"] = (f["states"].groupby(["target", "result_state"]).size().unstack(fill_value=0).reset_index())
    f["parameters"] = dict(pad=pad, step=step, per_tile=per_tile, k=k, max_flagged_share=max_flagged_share,
                           n_tiling_words=len(plan["words"]), regions=[list(x) for x in plan["regions"]],
                           followup_given=True, pedigree_given=ped is not None)
    paths = RP.write_report(f, out_dir)
    pd.DataFrame(summary).to_csv(os.path.join(out_dir, "FOLLOWUP_pass_summary.tsv"), **KW)
    f["plan"], f["pass_summary"], f["paths"] = plan, pd.DataFrame(summary), paths
    return f
