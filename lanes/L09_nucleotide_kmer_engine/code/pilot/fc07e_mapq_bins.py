"""MAPQ intervals pass (change request of lane L34, 2026-12-01) and extended-family pass (coordinator request of 1 Dec,
lane L41): lane glue around fc07c_cohort_gfc.py `count` with `--mapq-edges` / `--panels-root` and the stores of
fc07c_stream_count.py. PREPARED by the coding worker; `run` starts samtools under WSL and needs the author's go (--go).
Nothing here writes into the cohort run folder of 1 Dec or into the L09 panels folder.

  python fc07e_mapq_bins.py extend --extra-panels <panel folder or root>[,...] --panels-root <NEW root> [--extra-genes T.tsv]
                                   [--extra-cache DIR] [--allow-missing] [--panel-set L41]
        no WSL, no read: extended panels root = L09 word list + additional panels (fc07f_panel_extension.py): load check
        of every panel (refusal on mismatch), merged word list, roles, PANEL_OVERLAP.tsv
  python fc07e_mapq_bins.py bed    --out-root R [--panels-root P] [--pad 1000] [--family-span]
        no WSL, reference side: the region list of the region-first route (R\\regions_mapq_bins.bed + manifest + per-panel
        table); with an extended root the regions of the extra panels are added and reported per panel
  python fc07e_mapq_bins.py run    --go --out-root R --mapq-edges 1,10,20,30,60 [--panels-root P] [--fish-list A,B | --max-fish N]
                                   [--read-source regions+unmapped --bed R\\regions_mapq_bins.bed [--reference-root RA]] [--accept-gate]
        WSL: one fish at a time, count + parity; per-fish checkpoint (a counted fish is skipped); state in
        R\\RESUME_mapq_bins.md after every fish; stops when a parity check fails (exit 6 full decode, exit 7 region gate)
  python fc07e_mapq_bins.py parity --fish F --out-root R [--panels-root P] [--reference-root RA]
        no WSL: test T4. Full decode: the store summed by the default rule equals the stored cohort arrays of that fish for
        every word of the L09 list. Region-first: recovery and MAPQ >= 20 share per family against the full decode
  python fc07e_mapq_bins.py bins   --fish F | --all  --out-root R [--panels-root P] [--all-policies] [--no-normalise]
        no WSL: word class x MAPQ class table per fish (target sums, control sums, normalized abundance both ways)
  python fc07e_mapq_bins.py status --out-root R [--panels-root P]

Parity criterion of the region route (change request T4; L09 decision 11): per family, all-MAPQ word counts recovered
>= 0.995 of the full decode and the MAPQ >= 20 share within 0.01 of the full-decode share; else full decode for that
family. Reference of the criterion: the stored cohort arrays (L09 word list: the 8 cohort families only), or, with
`--reference-root RA`, the full decode of the SAME fish counted on the SAME word list under RA (the reference fish of the
extended pass: every family, old and new). A family whose words have no full-decode reference is NOT passed: it is listed
(NO_FULL_DECODE_REFERENCE) and stops the gate like a failed family.
Normalization per interval is an AUTHOR DECISION (A1): both are written, none is chosen here:
  control of the SAME MAPQ class ("abundance as seen at this MAPQ") and control of ALL classes (share of the family's
  reads at this MAPQ, in copy equivalents; the classes add up to the all-MAPQ estimate).
"""
from __future__ import annotations

# ##########################################################################################################################
# MRB063 - METHOD UNDER REVIEW (re-verify of 12 Dec 2026, N17; METHOD_REVIEW_BACKLOG.tsv): FAMILY MEMBERSHIP BY DESCRIPTION
# LABEL. The `bed` step (regions of the MAPQ-bin pass, about line 470: `t[(t.fam == lab) & (t.hap == "Gar")]`) takes the
# gene bodies of each cohort family by EQUALITY OF THE LiftOn DESCRIPTION TEXT (FAMILIES of fc07c_cohort_gfc.py). This is
# a name-based grouping: it decides which gene intervals enter the region list. Logic and numbers unchanged in this
# fix round; the id-keyed route is nkmer.membership.load_family_membership (registered table).
# ##########################################################################################################################
import warnings as _warnings
_MRB063 = ("family membership by description label: MRB063, method under review (fc07e_mapq_bins.py bed: gene bodies of a "
           "cohort family selected by equality of the LiftOn description text)")
_warnings.warn(_MRB063, UserWarning, stacklevel=1)
print("WARNING " + _MRB063, file=__import__("sys").stderr)

import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DATE = "2026-12-01"
K = 31
QS = (0, 20)
LEGACY_GROUPS = ("N_lo", "N_hi", "D_lo", "D_hi")
PARITY_MIN_RECOVERY = 0.995       # change request T4 (L09 decision 11)
PARITY_MAX_SHARE_DIFF = 0.01      # change request T4
DEFAULT_ROOT = r"D:\_WL_GFC_SD_closure_2026-11-29_data\L34_MAPQ_2026-12-01\mapq_bins"
GFF_GAR = (r"F:\data\Siluriformes_comparative_v1.0\_synteny_geneanchor_miniprot\REDO_2026_final_frames\bed"
           r"\fClaHyb_Gar_LG.busco_miniprot.gff")
MIR430 = ("C_gar_LG14", 1442992, 2109857, 40000)     # W25 interval and its padding (fc07b_region_parity.py)
DUPS = {"included": ("N", "D"), "excluded": ("N",)}
NO_REF = "NO_FULL_DECODE_REFERENCE (not passed: needs the reference fish by full decode on this word list)"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def driver():
    import fc07c_cohort_gfc as C
    return C


def read_meta(d):
    with open(os.path.join(d, "RUN_META.json")) as fh:
        return json.load(fh)


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=str)
    os.replace(tmp, path)


def write_tsv(path, table):
    tmp = path + ".tmp"
    table.to_csv(tmp, sep="\t", index=False, lineterminator="\n")
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------ store access (pure)
def class_names(meta):
    """MAPQ classes of an interval store, in the order of its groups (m0, m1-9, ..., m255, unmapped, unmapped_m20+)."""
    return [g[2:] for g in meta["groups"] if g.startswith("N_")]


def legacy_sum(d, meta, q, group):
    """One default group (N_lo / N_hi / D_lo / D_hi) of the store in folder d, as int64: the array itself for a store of
    the default mode, the exact sum of the mapped groups for an interval store."""
    if "mapq_edges" not in meta:
        names = [group]
    elif not meta.get("legacy_map"):
        raise ValueError(f"{d}: MAPQ edges {meta['mapq_edges']} do not hold 20: the default groups cannot be rebuilt")
    else:
        names = meta["legacy_map"][group]
    return sum(np.load(os.path.join(d, f"counts_{g}_q{q}.npy")).astype(np.int64) for g in names)


def class_sum(d, q, cls, dup):
    return sum(np.load(os.path.join(d, f"counts_{x}_{cls}_q{q}.npy")).astype(np.int64) for x in DUPS[dup])


def word_maps(new_union, ref_union):
    """Two sorted word lists -> (new_idx, ref_map): new_idx[i] = position in the new list of reference word i (None when a
    reference word is missing from the new list); ref_map[j] = position in the reference list of new word j, -1 = none."""
    new_union, ref_union = np.asarray(new_union, np.uint64), np.asarray(ref_union, np.uint64)
    pos = np.minimum(np.searchsorted(new_union, ref_union), max(new_union.size - 1, 0))
    if new_union.size == 0 or not (new_union[pos] == ref_union).all():
        return None, None
    ref_map = np.full(new_union.size, -1, np.int64)
    ref_map[pos] = np.arange(ref_union.size)
    return pos, ref_map


# ------------------------------------------------------------------------------------------------ parity (T2 / T4)
def parity_exact(new_dir, old_dir, qs=QS, new_idx=None):
    """Full-decode store against a default-mode / interval store of the same stream: every default group, every word.
    new_idx (word_maps): the new store was counted on a LARGER word list; its arrays are read at the positions of the
    reference's words (the words added by the extension have no stored reference and are not compared here).
    Returns (table, ok)."""
    mn, mo = read_meta(new_dir), read_meta(old_dir)
    rows = []
    for q in qs:
        for g in LEGACY_GROUPS:
            a = legacy_sum(old_dir, mo, q, g)
            b = legacy_sum(new_dir, mn, q, g)
            if new_idx is not None:
                b = b[new_idx]
            same = a.shape == b.shape
            rows.append(dict(min_base_quality=q, group=g, summed_from="+".join((mn.get("legacy_map") or {}).get(g, [g])),
                             n_words=int(a.size), n_words_different=int((a != b).sum()) if same else int(max(a.size, b.size)),
                             count_sum_stored=int(a.sum()), count_sum_intervals=int(b.sum()),
                             max_abs_difference=int(np.abs(a - b).max()) if same and a.size else -1))
    keys = ("records", "bases", "duplicates", "unmapped", "mapq_ge20", "mapq255") + (() if new_idx is not None else ("n_words", "words_hash"))
    for key in keys:
        rows.append(dict(min_base_quality="", group=f"RUN_META.{key}", summed_from="", n_words=0,
                         n_words_different=int(mn.get(key) != mo.get(key)), count_sum_stored=mo.get(key),
                         count_sum_intervals=mn.get(key), max_abs_difference=""))
    if "group_records" in mn:        # the per-group record totals add up to the stream total
        tot = int(sum(mn["group_records"].values()))
        rows.append(dict(min_base_quality="", group="sum of group_records", summed_from="all groups", n_words=0,
                         n_words_different=int(tot != mn["records"]), count_sum_stored=mn["records"], count_sum_intervals=tot,
                         max_abs_difference=""))
    T = pd.DataFrame(rows)
    return T, bool((T.n_words_different == 0).all())


def parity_region(new_dir, old_dir, roles, qs=QS, ref_map=None):
    """Region-first store against the full-decode store of the same fish. roles: DataFrame with union_index (of the
    region store's word list), word_class, family, role. One row per base quality x duplicates x unit (family = all panel
    words of the family; each word class; each control set; NEG- words). Verdict on the family rows only (the criterion
    of the change request). ref_map (word_maps): the reference was counted on a smaller word list; a family with a word
    outside it gets the verdict NO_FULL_DECODE_REFERENCE and is returned with the failed families.
    Returns (table, families that did not pass)."""
    mn, mo = read_meta(new_dir), read_meta(old_dir)
    fam_rows = roles[roles.role == "family_panel"]
    units = [("family", f, g.union_index.to_numpy()) for f, g in fam_rows.groupby("family")]
    units += [("word_class", c, g.union_index.to_numpy()) for c, g in fam_rows.groupby("word_class")]
    units += [(r, c, g.union_index.to_numpy()) for (r, c), g in roles[roles.role.isin(["control", "NEG"])].groupby(["role", "word_class"])]
    has_ref = {(k_, n_): True if ref_map is None else bool((ref_map[i_] >= 0).all()) for k_, n_, i_ in units}

    def ref(a):
        if ref_map is None:
            return a
        return np.where(ref_map >= 0, a[np.maximum(ref_map, 0)], 0)
    rows = []
    for q in qs:
        full = {g: ref(legacy_sum(old_dir, mo, q, g)) for g in LEGACY_GROUPS}
        reg = {g: legacy_sum(new_dir, mn, q, g) for g in LEGACY_GROUPS}
        for dup, ds in DUPS.items():
            f_all = sum(full[f"{x}_{s}"] for x in ds for s in ("lo", "hi"))
            f_hi = sum(full[f"{x}_hi"] for x in ds)
            r_all = sum(reg[f"{x}_{s}"] for x in ds for s in ("lo", "hi"))
            r_hi = sum(reg[f"{x}_hi"] for x in ds)
            for kind, name, idx in units:
                fa, fh, ra, rh = (int(v[idx].sum()) for v in (f_all, f_hi, r_all, r_hi))
                known = has_ref[(kind, name)]
                rec = ra / fa if (fa and known) else np.nan
                sf, sr = (fh / fa if (fa and known) else np.nan), (rh / ra if ra else np.nan)
                diff = sr - sf if (fa and ra and known) else np.nan
                if not known:
                    verdict = NO_REF if kind == "family" else "reported (no full-decode reference for these words)"
                elif kind != "family":
                    verdict = "reported (the criterion is per family)"
                elif not np.isfinite(rec) or not np.isfinite(diff):
                    verdict = "NOT_EVALUABLE (no count)"
                elif rec >= PARITY_MIN_RECOVERY and abs(diff) <= PARITY_MAX_SHARE_DIFF:
                    verdict = "PASS_REGION_MODE"
                else:
                    verdict = "FAIL_FULL_DECODE_FOR_THIS_FAMILY"
                rows.append(dict(min_base_quality=q, duplicates=dup, unit_type=kind, unit=name, n_words=int(idx.size),
                                 n_words_more_in_regions=int((r_all[idx] > f_all[idx]).sum()) if known else -1,
                                 count_all_mapq_full_decode=fa if known else np.nan, count_all_mapq_regions=ra, recovered=rec,
                                 share_mapq_ge20_full_decode=sf, share_mapq_ge20_regions=sr, share_difference=diff,
                                 criterion=f"recovered >= {PARITY_MIN_RECOVERY} and |share difference| <= {PARITY_MAX_SHARE_DIFF}",
                                 verdict=verdict))
    T = pd.DataFrame(rows)
    fam = T[T.unit_type == "family"]
    failed = sorted(set(fam.unit[fam.verdict != "PASS_REGION_MODE"]))
    return T, failed


def reference_dir(C, fish, ref_root=None):
    """Folder of the full-decode reference of this fish and what it is: the fish folder of --reference-root when it holds
    a complete full-decode store, else the cohort run of 1 Dec."""
    if ref_root:
        d = os.path.join(os.path.abspath(ref_root), "fish", fish)
        try:
            m = read_meta(d)
            if m.get("complete") and m.get("read_source", "full") == "full":
                return d, "reference root (full decode of this fish)"
        except (OSError, ValueError):
            pass
    return os.path.join(C.COHORT_FISHD, fish), "cohort run of 1 Dec (L09 word list)"


def cmd_parity(fish, root, ref_root=None):
    C = driver()
    d = os.path.join(root, "fish", fish)
    meta = read_meta(d)
    old, kind = reference_dir(C, fish, ref_root)
    out = dict(fish=fish, read_source=meta.get("read_source", "full"), mapq_edges=meta.get("mapq_edges"), stored_arrays=old,
               reference=kind, checked=time.strftime("%Y-%m-%d %H:%M:%S"))
    new_idx = ref_map = None
    if not os.path.exists(os.path.join(old, "RUN_META.json")):
        out.update(status="NO_STORED_ARRAYS", note="no full-decode store of this fish: parity not testable")
        write_json(os.path.join(d, "PARITY.json"), out)
        log(fish, "parity", json.dumps(out)[:600])
        return out
    mo = read_meta(old)
    if os.path.normcase(os.path.abspath(old)) == os.path.normcase(os.path.abspath(d)):
        out.update(status="FAIL", note="the reference folder is the folder under test")
    elif mo.get("words_hash") != meta.get("words_hash"):
        # another word list: only the cohort list inside an extended list is supported (the map is exact, word by word)
        new_union = np.load(os.path.join(C.PANELS, "UNION_words.npy")).astype(np.uint64)
        ref_union = np.load(os.path.join(C.COHORT_PANELS, "UNION_words.npy")).astype(np.uint64)
        if C.core.kmer_set_hash(new_union, K) != meta.get("words_hash") or C.core.kmer_set_hash(ref_union, K) != mo.get("words_hash"):
            out.update(status="FAIL", note="the two stores were counted on different word lists and they are not (this panels root, "
                                           "the L09 list): give --panels-root of the store under test / a reference of the same list")
        else:
            new_idx, ref_map = word_maps(new_union, ref_union)
            if new_idx is None:
                out.update(status="FAIL", note="words of the reference list are missing from the list of the store under test")
            out["words_compared"] = f"the {ref_union.size:,} words of the L09 list inside the {new_union.size:,} words of this store"
    if "status" not in out and out["read_source"] == "full":
        T, ok = parity_exact(d, old, QS, new_idx)
        write_tsv(os.path.join(d, f"PARITY_{fish}.tsv"), T)
        out.update(status="PASS" if ok else "FAIL", rows_different=int((T.n_words_different != 0).sum()),
                   note="store summed by the default rule against the stored full-decode arrays, every compared word, 8 arrays + record totals")
    elif "status" not in out:
        roles = C.load_roles()
        T, failed = parity_region(d, old, roles, QS, ref_map)
        write_tsv(os.path.join(d, f"PARITY_{fish}.tsv"), T)
        fam = T[T.unit_type == "family"]
        noref = sorted(set(fam.unit[fam.verdict == NO_REF]))
        real = [f for f in failed if f not in noref]
        out.update(status="PASS" if not failed else ("FAIL" if real else "PARTIAL_REFERENCE"),
                   families_tested=int(fam.unit.nunique()), families_passed=sorted(set(fam.unit) - set(failed)),
                   families_full_decode_required=real, families_without_full_decode_reference=noref,
                   note="region-first against the full-decode arrays; verdict per family (4 rows each: base quality x duplicates); "
                        "PARTIAL_REFERENCE = every family with a reference passed, the listed families have none in this fish")
    write_json(os.path.join(d, "PARITY.json"), out)
    log(fish, "parity", json.dumps(out)[:900])
    return out


# ------------------------------------------------------------------------------------------------ bins table
def bins_table(d, roles, fish="", qs=QS, dups=("included", "excluded"), normalise=None):
    """Long table of one interval store: one row per base quality x duplicates x MAPQ class (+ ALL) x word class
    (family panel classes, control sets, NEG- words). Word-count sums only; normalise = callable
    (q, dup, cls, counts_class, counts_all) -> DataFrame of abundance columns keyed by word_class (see cmd_bins).
    With the roles of an extended panels root the rows carry panel_set and n_words_in_other_classes (words that also
    belong to another word class: counted once in the reads, summed in each class)."""
    meta = read_meta(d)
    classes = class_names(meta)
    rec = meta.get("group_records", {})
    use = roles[roles.role.isin(["family_panel", "control", "NEG"])]
    groups = []
    for (r, c, f), g in use.groupby(["role", "word_class", "family"], sort=False):
        groups.append((r, c, f, g.union_index.to_numpy(), g.panel_set.iloc[0] if "panel_set" in g else "",
                       int((g.n_classes_with_word > 1).sum()) if "n_classes_with_word" in g else 0))
    rows, extra = [], []
    for q in qs:
        for dup in dups:
            per = {c: class_sum(d, q, c, dup) for c in classes}
            tot = sum(per.values())
            per["ALL"] = tot
            for cls in classes + ["ALL"]:
                n_rec = (sum(rec.get(f"{x}_{cls}", 0) for x in DUPS[dup]) if cls != "ALL" else
                         sum(rec.get(f"{x}_{c}", 0) for x in DUPS[dup] for c in classes))
                for role, wc, fam, idx, pset, nsh in groups:
                    s, a = int(per[cls][idx].sum()), int(tot[idx].sum())
                    rows.append(dict(fish=fish, read_source=meta.get("read_source", "full"), min_base_quality=q, duplicates=dup,
                                     mapq_class=cls, role=role, word_class=wc, family=fam, panel_set=pset, n_words=int(idx.size),
                                     n_words_in_other_classes=nsh,
                                     records_in_class=int(n_rec), word_count_sum=s, word_count_sum_all_classes=a,
                                     share_of_all_classes=(s / a if a else np.nan),
                                     n_words_seen=int((per[cls][idx] > 0).sum())))
                if normalise is not None:
                    e = normalise(q, dup, cls, per[cls], tot)
                    if e is not None and len(e):
                        e.insert(0, "mapq_class", cls)
                        e.insert(0, "duplicates", dup)
                        e.insert(0, "min_base_quality", q)
                        extra.append(e)
    T = pd.DataFrame(rows)
    if extra:
        T = T.merge(pd.concat(extra, ignore_index=True), on=["min_base_quality", "duplicates", "mapq_class", "word_class"], how="left")
    return T


def make_normaliser(C, fish, roles, meta):
    """Normalized abundance through the engine's frozen-panel estimator (nkmer.panel_dosage, estimator ratio_of_sums,
    GC-class trimmed mean, the settings of the cohort table), once per control set and per denominator:
    control words of the SAME MAPQ class, and control words of ALL classes."""
    import nkmer
    fam = roles[roles.role == "family_panel"].reset_index(drop=True)
    ctl = {n: g.reset_index(drop=True) for n, g in roles[roles.role == "control"].groupby("word_class")}
    units = {c: (float(g.n_units.iloc[0]), g.unit.iloc[0]) for c, g in fam.groupby("word_class")}
    words = fam[["kmer_int", "word_class", "multiplicity", "gc_count", "pos0"]].copy()
    fi = fam.union_index.to_numpy()
    rs = meta.get("read_source", "full")
    pv = "F-C07c cohort panels v1.0.2 (see PANELS_manifest.json)" + (" + additional panels of the extended root" if C.extended_panels() else "")

    def one(counts_target, counts_control, tag, pol):
        sets = {n: (g.gc_count.to_numpy(), counts_control[g.union_index.to_numpy()].astype(float)) for n, g in ctl.items()}
        est, _d, _s = nkmer.panel_dosage(words, counts_target[fi].astype(float), sets, K, units, fish, read_source=rs, policy=pol,
                                         n_boot=0, panel_version=pv,
                                         panel_reference_sha256=C.SHA102, approved_reference_sha256=C.SHA102,
                                         assembly_version=C.ASSEMBLY)
        e = est[est.estimator == "ratio_of_sums"]
        keep = dict(estimate=f"abundance_{tag}", ratio=f"ratio_{tag}", estimate_zeros_excluded=f"abundance_zeros_excluded_{tag}",
                    control_depth_global=f"control_depth_global_{tag}", status=f"status_{tag}", qc_flags=f"qc_flags_{tag}")
        cols = [c for c in keep if c in e.columns]
        return e[["target", "control_set", "unit", "n_units_reference"] + cols].rename(columns=dict(keep, target="word_class"))

    def normalise(q, dup, cls, counts_class, counts_all):
        pol = f"minQ={q}|duplicates {dup}|MAPQ class {cls}"
        a = one(counts_class, counts_class, "control_same_class", pol)
        b = one(counts_class, counts_all, "control_all_classes", pol)
        e = a.merge(b.drop(columns=["unit", "n_units_reference"]), on=["word_class", "control_set"], how="outer")
        e["control_set_valid_for_read_source"] = [rs == "full" or "BUSCO" in c for c in e.control_set]
        e["estimand"] = ("copy equivalents: assembled units x [family words counted in the records of this MAPQ class / "
                         "(multiplicity x single-copy control depth of the same GC class)]; control depth from the same MAPQ "
                         "class (control_same_class) or from all classes (control_all_classes); an estimate, not a validated "
                         "copy number; the normalization of record is an author decision (A1)")
        return e
    return normalise


def cmd_bins(fish, root, all_policies=False, normalise=True, force=False):
    C = driver()
    d = os.path.join(root, "fish", fish)
    out = os.path.join(d, f"MAPQ_BINS_{fish}.tsv")
    if os.path.exists(out) and not force:
        log(fish, "bins table exists (checkpoint):", out)
        return out
    meta = read_meta(d)
    if not meta.get("complete") or "mapq_edges" not in meta:
        sys.exit(f"{d}: not a complete MAPQ interval store")
    union = np.load(os.path.join(C.PANELS, "UNION_words.npy"))
    if meta["n_words"] != union.size or meta["words_hash"] != C.core.kmer_set_hash(union, K):
        sys.exit(f"counts of {d} are not for the word list of {C.PANELS} (give the --panels-root the store was counted on)")
    roles = C.load_roles()
    t0 = time.time()
    norm = make_normaliser(C, fish, roles, meta) if normalise else None
    if norm is not None and not all_policies:           # default: the original policy only (minQ 0, duplicates included)
        base = norm
        norm = lambda q, dup, cls, cc, ca: base(q, dup, cls, cc, ca) if (q == 0 and dup == "included") else None  # noqa: E731
    T = bins_table(d, roles, fish, QS, ("included", "excluded"), norm)
    T["mapq_edges"] = ",".join(map(str, meta["mapq_edges"]))
    write_tsv(out, T)
    log(fish, f"bins table: {len(T):,} rows, {time.time() - t0:.0f} s ->", out)
    return out


# ------------------------------------------------------------------------------------------------ region list (route B)
def merge_points(contig_idx, pos, names, k=K, pad=1000):
    """Reference occurrences of words (contig index, 0-based start) -> merged intervals [(contig, start0, end)], each
    occurrence [pos - pad, pos + k + pad). Vectorised (millions of occurrences)."""
    contig_idx, pos = np.asarray(contig_idx), np.asarray(pos, np.int64)
    out = []
    for ci in np.unique(contig_idx):
        p = np.sort(pos[contig_idx == ci])
        s, e = np.maximum(p - pad, 0), p + k + pad
        brk = np.flatnonzero(s[1:] > np.maximum.accumulate(e)[:-1]) + 1
        st = np.r_[0, brk]
        en = np.r_[brk, p.size]
        emax = np.maximum.accumulate(e)
        out += [(str(names[int(ci)]), int(s[a]), int(emax[b - 1])) for a, b in zip(st, en)]
    return out


def extra_panel_parts(sources, reference, reference_sha256, pad=1000, base_cache=None, gar_prefix="C_gar_"):
    """Regions of the additional panels of an extended panels root (EXTRA_PANELS.json): per panel the Gar gene bodies
    +- pad and, once the panel's candidate words are in a reference cache, every Gar occurrence of a candidate word
    +- pad. Returns ({'<panel>|gene_bodies': intervals, '<panel>|candidate_word_occurrences_Gar': intervals}, {panel: states})."""
    import fc07f_panel_extension as X
    parts, states = {}, {}
    for pid, pdir in (sources.get("panels") or {}).items():
        targets = os.path.join(os.path.dirname(pdir), f"targets_{pid}.tsv")
        genes, gsrc = X.gene_body_intervals(pid, sources.get("genes_table"), targets, gar_prefix)
        parts[f"{pid}|gene_bodies"] = [(c, s - pad, e + pad) for c, s, e in genes]
        caches = list(sources.get("extra_cache") or []) + [os.path.join(os.path.dirname(os.path.dirname(pdir)), "cache"), base_cache]
        occ, ostate = X.candidate_word_intervals(targets, reference, caches, reference_sha256, merge_points, pad, gar_prefix, K)
        parts[f"{pid}|candidate_word_occurrences_Gar"] = occ
        states[pid] = dict(gene_bodies=f"{len(genes)} Gar gene bodies ({gsrc})", candidate_words=ostate)
    return parts, states


def summarise_parts(parts, lengths, order):
    """Merged region list of all parts + per part and per panel (the text before '|' of a part name) the number of merged
    regions and bp. Returns (regions, per-part dict, per-panel table)."""
    import nkmer
    size = {n: dict(n_intervals=len(iv), bp_merged=int(sum(e - s for _c, s, e in nkmer.merge_regions(iv, 0, lengths, order))))
            for n, iv in parts.items()}
    regs = nkmer.merge_regions([x for iv in parts.values() for x in iv], 0, lengths, order)
    rows = []
    for pid in dict.fromkeys(n.split("|")[0] for n in parts if "|" in n):
        own = {n: iv for n, iv in parts.items() if n.split("|")[0] == pid}
        m = nkmer.merge_regions([x for iv in own.values() for x in iv], 0, lengths, order)
        rows.append(dict(panel=pid, n_regions=len(m), bp=int(sum(e - s for _c, s, e in m)),
                         **{f"bp_{n.split('|')[1]}": size[n]["bp_merged"] for n in own},
                         **{f"n_regions_{n.split('|')[1]}": len(nkmer.merge_regions(iv, 0, lengths, order)) for n, iv in own.items()}))
    return regs, size, pd.DataFrame(rows)


def cmd_bed(root, pad=1000, family_span=False):
    """Region list of the region-first route, in the CRAM frame (fClaHyb_Gar_LG v1.0; coordinates of v1.0.2 are the
    same): Gar gene bodies of every family + every Gar occurrence of a gene-body candidate word (accepted and rejected;
    positions from the reference union pass in the cache, NOT recomputed) + the BUSCO-subset control genes, each padded
    by `pad`; the miR-430 array with its W25 padding. `--family-span` adds the whole span between the first and the last
    Gar copy of a family on each chromosome. With an extended panels root (--panels-root) the regions of every additional
    panel are added (extra_panel_parts) and reported per panel; a panel whose candidate words are not in a reference
    cache yet is carried with its gene bodies only and said so. Unplaced reads ('*') are added by the pipeline."""
    C = driver()
    import nkmer
    from nkmer import core
    from nkmer.cache import CountStore
    os.makedirs(root, exist_ok=True)
    fai = core.read_fai(C.REF_GAR_V10)
    lengths, order = {c: v[0] for c, v in fai.items()}, list(fai)
    t = C.lifton()
    parts = {}
    genes = [(r.chrom, int(r.start0), int(r.end), fid) for fid, lab, _w in C.FAMILIES for r in t[(t.fam == lab) & (t.hap == "Gar")].itertuples()]
    parts["family_gene_bodies"] = [(c, s - pad, e + pad) for c, s, e, _f in genes]
    if family_span:
        g = pd.DataFrame(genes, columns=["c", "s", "e", "f"]).groupby(["f", "c"]).agg(s=("s", "min"), e=("e", "max")).reset_index()
        parts["family_spans"] = [(r.c, int(r.s) - pad, int(r.e) + pad) for r in g.itertuples()]
    parts["miR430_array"] = [(MIR430[0], MIR430[1] - MIR430[3], MIR430[2] + MIR430[3])]
    # candidate words of the gene bodies (the targets of the panels step, both haplotypes), positions from the cache
    fai102 = core.read_fai(C.REF102)
    cand = []
    for fid, _lab, _w in C.FAMILIES:
        T = pd.read_csv(os.path.join(C.COHORT_PANELS, f"targets_{fid}.tsv"), sep="\t")
        for r in T.itertuples():
            cand.append(np.unique(core.kmers_of(core.fetch(C.REF102, fai102, r.contig, int(r.start0), int(r.end)), K)[0]))
    ks = np.unique(np.concatenate(cand))
    store = CountStore(C.CACHE, "reference", C.SHA102, K, os.path.basename(C.REF102))
    counts, _used = store.lookup(ks, False)
    if (counts < 0).any():
        sys.exit(f"{int((counts < 0).sum()):,} of {ks.size:,} candidate words are not in the reference cache {store.dir}: "
                 "nothing is recomputed here (the cache is read-only for this step)")
    _hi, hc, hp = store.hits(ks)
    names = np.array([str(c) for c in store.manifest["contigs"]], dtype=object)
    gar = np.array([n.startswith("C_gar_") for n in names])[hc]
    parts["candidate_word_occurrences_Gar"] = merge_points(hc[gar], hp[gar], names, K, pad)
    # control genes: the BUSCO genes that hold the control words of the BUSCO subset
    z = np.load(C.BUSCO_SUBSET, allow_pickle=True)
    want = set(z["gene"][z["inside"]].tolist()) - {""}
    gg = nkmer.read_miniprot_gff(GFF_GAR)[0]
    gg = gg[gg.gene_id.isin(want)]
    parts["control_genes_BUSCO_subset"] = [(r.contig, int(r.start0) - pad, int(r.end) + pad) for r in gg.itertuples()]
    extra_states = {}
    if C.extended_panels():
        with open(os.path.join(C.PANELS, "EXTRA_PANELS.json")) as fh:
            sources = json.load(fh)
        xp, extra_states = extra_panel_parts(sources, C.REF102, C.SHA102, pad, C.CACHE)
        parts.update(xp)
    regs, size, per_panel = summarise_parts(parts, lengths, order)
    bed = os.path.join(root, "regions_mapq_bins.bed")
    with open(bed + ".tmp", "w", newline="\n") as fh:
        for c, s, e in regs:
            fh.write(f"{c}\t{s}\t{e}\n")
    os.replace(bed + ".tmp", bed)
    if len(per_panel):
        per_panel["gene_bodies_state"] = [extra_states[p]["gene_bodies"] for p in per_panel.panel]
        per_panel["candidate_words_state"] = [extra_states[p]["candidate_words"] for p in per_panel.panel]
        write_tsv(os.path.join(root, "regions_mapq_bins.per_panel.tsv"), per_panel)
        print(per_panel.to_string(index=False))
    bp = int(sum(e - s for _c, s, e in regs))
    man = dict(bed=bed, sha256_16=hashlib.sha256(open(bed, "rb").read()).hexdigest()[:16], n_regions=len(regs), bp=bp, pad=pad,
               frame="fClaHyb_Gar_LG v1.0 (.fai order); candidate word positions from the v1.0.2 GarMac reference cache, Gar contigs",
               panels_root=C.PANELS, components=size, extra_panels=extra_states,
               extra_panels_without_candidate_word_regions=[p for p, s in extra_states.items() if s["candidate_words"].startswith("NOT AVAILABLE")],
               n_candidate_words=int(ks.size), n_candidate_occurrences_Gar=int(gar.sum()),
               n_control_genes_wanted=len(want), n_control_genes_found=int(gg.gene_id.nunique()), family_span=bool(family_span),
               projected_seconds_per_fish=f"{13 * bp / 1e6 + 50:.0f}-{15 * bp / 1e6 + 50:.0f} (13-15 s per Mb + 50 s: the measured "
                                          "region rates quoted in PASS_PLAN_six_MAPQ_intervals_2026-12-01.md; a projection)",
               note="reads carrying a family word but placed outside these regions are NOT read (the parity check on the reference fish measures the loss)",
               built=time.strftime("%Y-%m-%d %H:%M:%S"))
    write_json(os.path.join(root, "regions_mapq_bins.manifest.json"), man)
    print(json.dumps(man, indent=1))
    return bed


# ------------------------------------------------------------------------------------------------ run + resume
def words_hash_of(C):
    return C.union_hash() if C.extended_panels() else None


def fish_state(C, root, edges, read_source):
    rows = []
    for f in C.order_fish():
        d = os.path.join(root, "fish", f)
        done = C.fish_done(f, edges, read_source, words_hash_of(C))
        par, secs = {}, np.nan
        try:
            par = json.load(open(os.path.join(d, "PARITY.json")))
        except (OSError, ValueError):
            pass
        try:
            secs = json.load(open(os.path.join(d, "DRIVER_OK.json")))["seconds"]
        except (OSError, ValueError, KeyError):
            pass
        rows.append(dict(fish=f, counted=done, seconds=secs, parity=par.get("status", ""),
                         families_full_decode_required=",".join(par.get("families_full_decode_required", [])),
                         families_without_reference=",".join(par.get("families_without_full_decode_reference", [])),
                         bins_table=os.path.exists(os.path.join(d, f"MAPQ_BINS_{f}.tsv"))))
    return pd.DataFrame(rows)


def write_resume(C, root, edges, read_source, bed, note="", ref_root=None):
    S = fish_state(C, root, edges, read_source)
    done = S[S.counted]
    todo = list(S.fish[~S.counted])
    secs = done.seconds.dropna()
    proj = f"{secs.mean() * len(todo) / 3600:.1f} h for the {len(todo)} fish left (mean of the fish counted x fish left)" if len(secs) else "no fish counted yet"
    extra = (f" --panels-root {C.PANELS}" if C.extended_panels() else "") + \
            (f" --read-source {read_source} --bed {bed}" if read_source != "full" else "") + (f" --reference-root {ref_root}" if ref_root else "")
    txt = "\n".join([
        f"# MAPQ intervals pass: state at {time.strftime('%Y-%m-%d %H:%M')} (machine clock); rewritten after every fish",
        f"Output root: `{root}`; per fish `fish\\<FISH>\\` (counts_<group>_q<q>.npy, RUN_META.json, DRIVER_OK.json, PARITY.json, PARITY_<FISH>.tsv, MAPQ_BINS_<FISH>.tsv).",
        f"Panels root (word list + roles): `{C.PANELS}`" + (" (EXTENDED: L09 list + additional panels)" if C.extended_panels() else " (L09 list)"),
        f"MAPQ edges {edges}; read source {read_source}" + (f"; BED {bed}" if bed else "") + (f"; reference root {ref_root}" if ref_root else ""),
        f"Fish counted: {len(done)} of {len(S)}: {', '.join(done.fish) or '-'}",
        f"Parity: {', '.join(f'{r.fish} {r.parity}' for r in done.itertuples()) or '-'}",
        f"Still to do (in this order): {', '.join(todo) or '-'}",
        f"Seconds per fish (count step): {', '.join(str(int(s)) for s in secs) or '-'}; projection: {proj}",
        "Resume (one fish at a time; a counted fish is skipped; a fish folder without DRIVER_OK.json is counted again):",
        f"  `cd {os.path.dirname(HERE)}; python -B pilot\\fc07e_mapq_bins.py run --go --out-root {root} --mapq-edges {edges}{extra} --max-fish 8`",
        f"  then `python -B pilot\\fc07e_mapq_bins.py bins --all --out-root {root}" + (f" --panels-root {C.PANELS}" if C.extended_panels() else "") + "` (no WSL).",
        f"Note: {note}" if note else ""])
    tmp = os.path.join(root, "RESUME_mapq_bins.md.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(txt + "\n")
    os.replace(tmp, os.path.join(root, "RESUME_mapq_bins.md"))
    return S


def gate_message(par):
    return (f"status {par.get('status')}; failed (full decode required): {par.get('families_full_decode_required', [])}; "
            f"no full-decode reference: {par.get('families_without_full_decode_reference', [])}; passed: {len(par.get('families_passed', []))} "
            f"of {par.get('families_tested', '?')} families")


def cmd_run(root, edges, go=False, max_fish=0, fish_list="", read_source="full", bed=None, accept_gate=False, ref_root=None):
    """One fish at a time: count (WSL) + parity. Region route: the FIRST fish of the call is the gate fish; with
    --reference-root it must be the reference fish (a complete full-decode store on the same word list under that
    root), and the gate is evaluated for EVERY family of the panels root against it; exit 7 with the families that did
    not pass (failed, or without a reference)."""
    if not go:
        sys.exit("run starts WSL decodes: pass --go (author's go)")
    C = driver()
    C.set_out_root(root)
    os.makedirs(os.path.join(root, "fish"), exist_ok=True)
    wh = words_hash_of(C)
    want = [f for f in fish_list.split(",") if f]
    order = [f for f in C.order_fish() if not want or f in want]
    gate_file = os.path.join(root, "REGION_GATE_first_fish.json")
    n = 0
    for fish in order:
        if max_fish and n >= max_fish:
            break
        d = os.path.join(root, "fish", fish)
        if C.fish_done(fish, edges, read_source, wh) and os.path.exists(os.path.join(d, "PARITY.json")):
            continue
        gate_fish = read_source != "full" and not os.path.exists(gate_file)
        if read_source != "full" and not gate_fish and not accept_gate:
            g = json.load(open(gate_file))
            if g.get("status") != "PASS":
                write_resume(C, root, edges, read_source, bed, f"region gate of the first fish ({g['fish']}) not passed: {gate_message(g)}: stopped; "
                             "full decode for these families, or rerun with --accept-gate to go on for the families that passed", ref_root)
                log("REGION GATE NOT PASSED:", gate_message(g))
                sys.exit(7)
        if gate_fish and ref_root:
            rd, kind = reference_dir(C, fish, ref_root)
            if not kind.startswith("reference root") or read_meta(rd).get("words_hash") != C.union_hash():
                sys.exit(f"REFUSED: the gate fish {fish} has no complete full-decode store on this word list under {ref_root}: count the "
                         "reference fish by full decode first, and give it as the first fish (--fish-list)")
        if not C.fish_done(fish, edges, read_source, wh):
            rc = C.cmd_count(fish, go=True, mapq_edges=edges, read_source=read_source, bed=bed)
            if rc:
                write_resume(C, root, edges, read_source, bed, f"stopped before / during {fish} (code {rc}: 2 memory, 3 WSL health, 4 header, 5 pipeline exit); nothing retried", ref_root)
                sys.exit(rc)
        par = cmd_parity(fish, root, ref_root)
        n += 1
        if read_source == "full" and par["status"] == "FAIL":
            write_resume(C, root, edges, read_source, bed, f"PARITY FAILED for {fish}: the store does not add up to the stored cohort arrays; stopped", ref_root)
            sys.exit(6)
        if gate_fish:
            write_json(gate_file, par)
            if par["status"] != "PASS" and not accept_gate:
                write_resume(C, root, edges, read_source, bed, f"region gate on the first fish ({fish}): {gate_message(par)}; stopped for the decision", ref_root)
                log("REGION GATE NOT PASSED:", gate_message(par))
                sys.exit(7)
        write_resume(C, root, edges, read_source, bed, "", ref_root)
    write_resume(C, root, edges, read_source, bed, "", ref_root)


def cmd_extend(a):
    C = driver()
    import fc07f_panel_extension as X
    if not a.extra_panels or not a.panels_root:
        sys.exit("extend needs --extra-panels <folder or root>[,...] and --panels-root <NEW root>")
    expected = None
    if a.extra_genes:
        expected = sorted(set(pd.read_csv(a.extra_genes, sep="\t").fam))
    try:
        man = X.extend_root(a.base_root or C.COHORT_PANELS, [p for p in a.extra_panels.split(",") if p], a.panels_root, C.SHA102, C.HAP,
                            a.panel_set, expected, a.allow_missing,
                            dict(genes_table=os.path.abspath(a.extra_genes) if a.extra_genes else "",
                                 extra_cache=[os.path.abspath(p) for p in a.extra_cache.split(",") if p]), log)
    except (X.PanelSpecificityError, ValueError, FileNotFoundError) as e:
        sys.exit(f"extend: {e}")
    P = pd.read_csv(os.path.join(a.panels_root, "PANEL_OVERLAP.tsv"), sep="\t")
    print(P.to_string(index=False) if len(P) else "no word is shared between word classes")
    print(json.dumps({k: v for k, v in man.items() if k != "extra_panels"}, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["extend", "bed", "run", "parity", "bins", "status"])
    ap.add_argument("--out-root", default=DEFAULT_ROOT, help="NEW output root (default: the lane L34 data folder on D:)")
    ap.add_argument("--panels-root", default="", help="extended panels root (L09 list + additional panels); extend: the NEW root to build")
    ap.add_argument("--base-root", default="", help="extend: base panels root (default: the L09 cohort panels)")
    ap.add_argument("--extra-panels", default="", help="extend: panel folders or roots of panel folders, comma separated")
    ap.add_argument("--extra-genes", default="", help="extend: gene table of the extra panels (fam, hap, chrom, start0, end): expected panels + gene bodies of the bed step")
    ap.add_argument("--extra-cache", default="", help="extend: reference cache folder(s) holding the candidate-word positions of the extra panels")
    ap.add_argument("--panel-set", default="L41", help="extend: name of the set of additional panels (column panel_set)")
    ap.add_argument("--allow-missing", action="store_true", help="extend: go on when an expected panel is not built (listed in the manifest)")
    ap.add_argument("--reference-root", default="", help="region route: root of the full-decode reference fish (same word list)")
    ap.add_argument("--mapq-edges", default="1,10,20,30,60")
    ap.add_argument("--fish", default="")
    ap.add_argument("--fish-list", default="", help="run: only these fish (comma separated), in the driver's order")
    ap.add_argument("--max-fish", type=int, default=0)
    ap.add_argument("--read-source", default="full", choices=["full", "regions+unmapped"])
    ap.add_argument("--bed", default="")
    ap.add_argument("--pad", type=int, default=1000)
    ap.add_argument("--family-span", action="store_true")
    ap.add_argument("--accept-gate", action="store_true", help="run, region route: go on after a gate of the first fish that did not pass")
    ap.add_argument("--all", action="store_true", help="bins: every counted fish of the root")
    ap.add_argument("--all-policies", action="store_true", help="bins: normalized abundance for all 4 base-quality x duplicate policies")
    ap.add_argument("--no-normalise", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--go", action="store_true")
    a = ap.parse_args()
    if a.cmd == "extend":
        return cmd_extend(a)
    root = os.path.abspath(a.out_root)
    ref_root = os.path.abspath(a.reference_root) if a.reference_root else None
    C = driver()
    C.set_out_root(root)
    if a.panels_root:
        C.set_panels_root(a.panels_root)
    if ref_root and os.path.normcase(ref_root) == os.path.normcase(root):
        sys.exit("REFUSED: --reference-root is the root under test")
    if a.cmd == "bed":
        cmd_bed(root, a.pad, a.family_span)
    elif a.cmd == "run":
        cmd_run(root, a.mapq_edges, a.go, a.max_fish, a.fish_list, a.read_source, a.bed or None, a.accept_gate, ref_root)
    elif a.cmd == "parity":
        sys.exit(0 if cmd_parity(a.fish, root, ref_root)["status"] == "PASS" else 1)
    elif a.cmd == "bins":
        fish = [a.fish] if a.fish else []
        if a.all:
            fd = os.path.join(root, "fish")
            fish = sorted(f for f in os.listdir(fd) if "_head" not in f and os.path.exists(os.path.join(fd, f, "DRIVER_OK.json")))
        outs = [cmd_bins(f, root, a.all_policies, not a.no_normalise, a.force) for f in fish]
        if a.all and outs:
            p = os.path.join(root, f"MAPQ_BINS_all_fish_{DATE}.tsv")
            write_tsv(p, pd.concat([pd.read_csv(o, sep="\t", low_memory=False) for o in outs], ignore_index=True))
            log("written", p)
    elif a.cmd == "status":
        S = fish_state(C, root, a.mapq_edges, a.read_source)
        print(S.to_string(index=False))


if __name__ == "__main__":
    main()
