"""Frozen panels bound to their reference; rebuild on a new assembly version; frozen-panel dosage (round F-C07b).

require_reference   a panel folder (Catalogue.write: run_manifest.json carries reference_sha256 + panel_version) is
                    refused when the approved reference (a file, or its sha256) is another assembly version
                    (PanelReferenceError): nothing is counted against a panel built on another assembly.
rebuild             the path to a new assembly version (e.g. v1.0.2, where intervals were replaced by N): the same
                    target tables are read again ON THE NEW REFERENCE (coordinates carried only when contig names and
                    lengths are identical), every word is screened again on the new reference (a new cache store:
                    nothing is assumed from the old counts), and compare_states() reports word counts by state
                    against the old panel, with the words whose old occurrences touched the masked intervals.
panel_dosage        Layer-3 estimate from a FROZEN panel table (word, class, multiplicity in the target, position)
                    and one or more named control sets, side by side:
                      ratio_of_sums            sum(count) / sum(multiplicity x D(GC class))   (the W25 formula when
                                               the GC model is class_trimmed_mean: regression mode)
                      median_word_ratio        median over words of count / (multiplicity x D)
                      region_balanced_median   the engine rule of estimate_dosage: centre inside each region
                                               (tracts cut at region_block_bp), then across regions (needs pos0)
                    each multiplied by the assembled units of its class and written with its ESTIMAND (hairpin
                    equivalents and unit equivalents are different estimands: never converted, never averaged).
                    Every row carries read_source, control_set, gc_model and the read policy label.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import core
from .normalise import (make_gc_model, gc_diagnostics, class_support, model_class_support, borrow_flags,  # noqa: F401
                        HISTORICAL_MIN_PER_CLASS, HISTORICAL_TRIM_TOP)
from .settings import Settings


class PanelReferenceError(ValueError):
    pass


def read_panel_manifest(panel_dir, prefix=""):
    p = os.path.join(str(panel_dir), prefix + "run_manifest.json")
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p}: a panel folder holds run_manifest.json (written by Catalogue.write)")
    with open(p) as fh:
        return json.load(fh)


def require_reference(panel, reference=None, reference_sha256=None, cache_dir=None):
    """panel: a panel folder, a manifest dict or a Catalogue. reference: path of the approved FASTA (hashed), or give
    reference_sha256. Returns the panel manifest; raises PanelReferenceError when the panel is unbound or was built
    on another reference."""
    man = panel if isinstance(panel, dict) else (panel.manifest if hasattr(panel, "manifest") else read_panel_manifest(panel))
    built = (man.get("reference_sha256") or "").lower()
    if not built:
        raise PanelReferenceError("the panel manifest carries no reference_sha256 (built without a reference): it is "
                                  "UNSCREENED and cannot be counted as a panel")
    if reference_sha256 is None:
        if reference is None:
            raise ValueError("give reference (path) or reference_sha256")
        reference_sha256 = core.sha256_file(str(reference), memo_dir=cache_dir)
    if built != reference_sha256.lower():
        raise PanelReferenceError(
            f"panel {man.get('panel_version', '?')} was built on reference sha256 {built[:16]}... "
            f"({man.get('reference')}); the approved reference has {reference_sha256[:16]}...: counting is refused. "
            "Rebuild the panel on the approved assembly version (panel.rebuild).")
    return man


def same_coordinates(old_reference, new_reference):
    """True when both FASTA indexes hold the same contig names with the same lengths (a masked version)."""
    a, b = core.read_fai(str(old_reference)), core.read_fai(str(new_reference))
    if a is None or b is None:
        raise FileNotFoundError("both references need a .fai")
    return [(c, v[0]) for c, v in a.items()] == [(c, v[0]) for c, v in b.items()]


def rebuild(target_tsv, new_reference, old_reference=None, old_panel_dir=None, mask_bed=None, out_dir=None, k=None,
            cache_dir=None, targets_fasta=None, settings: Settings = None, log=None, approved_reference_sha256=None,
            **discover_kw):
    """Rebuild a panel on `new_reference` from the same target table. Returns (Catalogue, comparison or None).

    Interval targets are re-read on the new reference: allowed only when the old and new .fai agree on names and
    lengths (else PanelReferenceError: coordinates cannot be carried; lift the targets first). Targets inside
    N-masked intervals give no word. Every word is counted again on the new reference (new cache store)."""
    from .markers import discover
    from .targets import TargetSet
    if old_reference is not None and not same_coordinates(old_reference, new_reference):
        raise PanelReferenceError(f"{old_reference} and {new_reference} differ in contig names or lengths: target "
                                  "coordinates cannot be carried over; lift the target table first")
    tset = TargetSet.from_tsv(target_tsv, reference=new_reference, fasta=targets_fasta)
    cat = discover(tset, k=k, reference=new_reference, cache_dir=cache_dir, settings=settings, log=log,
                   approved_reference_sha256=approved_reference_sha256, **discover_kw)
    cat.manifest["rebuilt_from"] = dict(old_reference=str(old_reference) if old_reference else None,
                                        old_panel_dir=str(old_panel_dir) if old_panel_dir else None,
                                        mask_bed=str(mask_bed) if mask_bed else None, target_table=str(target_tsv))
    comp = None
    if old_panel_dir is not None:
        old = pd.read_csv(os.path.join(str(old_panel_dir), "marker_candidates.tsv"), sep="\t",
                          usecols=lambda c: c in ("kmer", "status", "reason", "ref_count", "off_target"), dtype={"kmer": str})
        comp = compare_states(old, cat.markers)
    if out_dir:
        cat.write(out_dir, occurrences=False)
        if comp is not None:
            comp["counts"].to_csv(os.path.join(out_dir, "REBUILD_states_old_vs_new.tsv"), sep="\t", index=False, lineterminator="\n")
            comp["changed"].to_csv(os.path.join(out_dir, "REBUILD_words_changed.tsv"), sep="\t", index=False, lineterminator="\n")
    return cat, comp


def compare_states(old_markers: pd.DataFrame, new_markers: pd.DataFrame):
    """Word counts by (old status, new status) and the list of words whose status, reference count or off-target
    count changed. A word present on one side only has status '(not a candidate)' on the other (e.g. words that
    existed only inside an interval now masked by N)."""
    a = old_markers[[c for c in ("kmer", "status", "reason", "ref_count", "off_target") if c in old_markers]].copy()
    b = new_markers[[c for c in ("kmer", "status", "reason", "ref_count", "off_target") if c in new_markers]].copy()
    j = a.merge(b, on="kmer", how="outer", suffixes=("_old", "_new"))
    for c in ("status_old", "status_new"):
        j[c] = j[c].fillna("(not a candidate)")
    counts = j.groupby(["status_old", "status_new"]).size().reset_index(name="n_words")
    diff = (j.status_old != j.status_new).to_numpy()
    for c in ("ref_count", "off_target"):
        if c + "_old" in j and c + "_new" in j:
            diff |= (pd.to_numeric(j[c + "_old"], errors="coerce").fillna(-1).to_numpy(float)
                     != pd.to_numeric(j[c + "_new"], errors="coerce").fillna(-1).to_numpy(float))
    ch = j[diff]
    return dict(counts=counts, changed=ch.reset_index(drop=True))


# ------------------------------------------------------------------------------------------------ frozen-panel dosage

def panel_dosage(words: pd.DataFrame, counts, control_sets: dict, k=31, units: dict = None, sample="", gc_model="class_trimmed_mean",
                 gc_model_kw=None, read_source="not declared", policy="", settings: Settings = None, n_boot=0, seed=20261130,
                 min_per_class=HISTORICAL_MIN_PER_CLASS, trim_top=HISTORICAL_TRIM_TOP, panel_version="",
                 panel_reference_sha256=None, approved_reference_sha256=None, assembly_version=""):
    """Dosage of the classes of a frozen panel for ONE fish under one or more control sets.

    words         DataFrame: kmer_int (canonical uint64), word_class, multiplicity (occurrences of the word in the
                  target, the q of spec 05 section 4), optional pos0 (position in the target, for regions) and
                  optional gc_count (else computed)
    counts        array aligned to `words` (NaN = not counted: the word is left out and reported as missing)
    control_sets  {name: (gc_count array of the control words, count array of the same fish)}: every estimate is
                  written once per control set; side by side with normalise.compare_control_sets
    units         {word_class: (assembled units of the reference, unit name)}, e.g. {'junction': (924, 'hairpin')}
    panel_reference_sha256 / approved_reference_sha256 / assembly_version
                  reference binding (fix round F-C07c): a mismatch is refused; without all three the rows carry
                  assembly_version NOT_BOUND and the flag REFERENCE_NOT_BOUND.
    Returns (estimates, normalisation diagnostics, GC-class support of the target words per control set and per zero
    rule, counted as each fitted model counts)."""
    from .stream import check_reference_binding
    binding = check_reference_binding(panel_reference_sha256, approved_reference_sha256, "panel_dosage")
    if binding == "bound" and not str(assembly_version).strip():
        binding = "NOT_BOUND"
    S = settings or Settings()
    units = units or {}
    w = words.reset_index(drop=True)
    N = np.asarray(counts, float)
    if N.size != len(w):
        raise ValueError("counts must be aligned to the panel words")
    gc = w.gc_count.to_numpy() if "gc_count" in w else core.gc_count(w.kmer_int.to_numpy(), k)
    mult = w.multiplicity.to_numpy(float)
    cls = w.word_class.to_numpy()
    rng = np.random.default_rng(seed)
    rows, diags, sups = [], [], []
    for cname, cval in control_sets.items():
        cgc, ccounts = np.asarray(cval[0], np.int64), np.asarray(cval[1], float)
        cgroups = np.asarray(cval[2]) if len(cval) > 2 and cval[2] is not None else None
        kw = dict(trim_top=trim_top, min_per_class=min_per_class) if gc_model in ("class_trimmed_mean", "class_median", "class_smooth") else {}
        kw.update(gc_model_kw or {})
        model = make_gc_model(gc_model, **kw).fit(cgc, ccounts)
        D, _nsup, basis = model.depth(gc)
        # the OTHER zero rule, always beside the first (request R02: the rule alone moved the miR-430 estimate by 19 %)
        primary_keeps_zeros = bool(getattr(model, "include_zeros", True))
        model_other, D_other, basis_other = None, None, None
        if hasattr(model, "include_zeros") and isinstance(gc_model, str):
            model_other = make_gc_model(gc_model, **dict(kw, include_zeros=not primary_keeps_zeros)).fit(cgc, ccounts)
            D_other, _n2, basis_other = model_other.depth(gc)
        D_keep, D_excl = (D, D_other) if primary_keeps_zeros else (D_other, D)
        # fix round F-C07c (review D5 / D6): support and borrowing per zero rule, from each fitted model's own counts
        rules = {("zeros_kept" if primary_keeps_zeros else "zeros_excluded"): (model, D, basis)}
        if model_other is not None:
            rules["zeros_excluded" if primary_keeps_zeros else "zeros_kept"] = (model_other, D_other, basis_other)
        primary_rule = "zeros_kept" if primary_keeps_zeros else "zeros_excluded"
        centre_txt = (f"{getattr(model, 'centre', model.name)}" + (f" (top trim {model.trim_top:g}" if hasattr(model, "trim_top") else " (")
                      + (f", min {model.min_per_class} per class)" if hasattr(model, "min_per_class") else ")"))
        dg = gc_diagnostics(cgc, ccounts, sample, cname, trim_top, min_per_class, unit="count per control word")
        dg.insert(3, "gc_model", getattr(model, "name", str(gc_model)))
        dg.insert(4, "policy", policy)
        dg.insert(5, "read_source", read_source)
        diags.append(dg)
        boots = []
        if n_boot:
            ok_c = np.flatnonzero(np.isfinite(ccounts))
            if cgroups is not None:        # resample whole groups (genes / windows): words of one gene are not independent
                ug, ginv = np.unique(cgroups[ok_c], return_inverse=True)
                members = [ok_c[ginv == i] for i in range(ug.size)]
            for _b in range(n_boot):
                if cgroups is not None:
                    pick = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
                else:
                    pick = rng.choice(ok_c, ok_c.size, replace=True)
                boots.append(make_gc_model(gc_model, **kw).fit(cgc[pick], ccounts[pick]).depth(gc)[0])
        for c in pd.unique(cls):
            sel = cls == c
            ok = sel & np.isfinite(N) & np.isfinite(D) & (D > 0)
            n_units, unit = units.get(c, (1.0, c))
            rule_sup, rule_flags, rule_unsup = {}, {}, {}
            for rname, (mdl, Dr, br_) in rules.items():
                s_ = model_class_support(mdl, gc[sel], weights=mult[sel])
                rule_sup[rname] = s_
                un = float(s_.loc[~s_.supported, "share_of_target_weight"].sum()) if len(s_) else np.nan
                rule_unsup[rname] = un
                okr = sel & np.isfinite(N) & np.isfinite(Dr) & (Dr > 0)
                fl = (["GC_CLASS_BELOW_MIN_CONTROLS"] if un > 0 else []) + borrow_flags(mdl, gc, br_, okr)
                rule_flags[rname] = fl
            sup = rule_sup[primary_rule].copy()
            for rname, s_ in rule_sup.items():
                sup[f"n_controls_{rname}"] = s_.n_controls.to_numpy()
                sup[f"supported_{rname}"] = s_.supported.to_numpy()
                sup[f"basis_{rname}"] = s_.basis.to_numpy()
            sup.insert(0, "control_set", cname)
            sup.insert(1, "word_class", c)
            sup["support_count"] = "model's own count per class: finite values, zero rule applied, after the top trim"
            sups.append(sup)
            unsupported = rule_unsup[primary_rule]
            other_rule = [r_ for r_ in rules if r_ != primary_rule]
            flags = list(rule_flags[primary_rule])
            for r_ in other_rule:     # the other zero rule's flags, named by the rule (never silent: review D5)
                flags += [f"{r_.upper()}_{f_.replace('GC_', '')}" for f_ in rule_flags[r_]]
            if str(read_source).startswith("regions"):
                flags.append("READ_SOURCE_REGIONS")
            if str(read_source) == "not declared":
                flags.append("READ_SOURCE_NOT_DECLARED")
            if binding != "bound":
                flags.append("REFERENCE_NOT_BOUND")
            base = dict(sample=sample, target=c, control_set=cname, gc_model=getattr(model, "name", str(gc_model)),
                        read_source=read_source, policy=policy, panel_version=panel_version,
                        assembly_version=assembly_version if binding == "bound" else "NOT_BOUND",
                        n_units_reference=n_units, unit=unit,
                        n_words=int(sel.sum()), n_words_missing=int((sel & ~np.isfinite(N)).sum()),
                        n_words_unnormalised=int((sel & np.isfinite(N) & ~(np.isfinite(D) & (D > 0))).sum()),
                        control_depth_global=model.global_depth, n_controls=model.n_controls, control_centre=centre_txt,
                        control_zero_rule=primary_rule,
                        bootstrap_unit=("control groups" if cgroups is not None else "control words") if n_boot else "",
                        share_target_weight_in_unsupported_gc_classes=round(unsupported, 5),
                        **{f"share_unsupported_{r_}": round(v_, 5) for r_, v_ in rule_unsup.items()},
                        **{f"qc_flags_{r_}": ";".join(v_) for r_, v_ in rule_flags.items()},
                        qc_flags=";".join(flags))
            if not ok.any():
                rows.append(dict(base, estimator="ratio_of_sums", estimate=np.nan, ratio=np.nan, status="NOT_COUNTED",
                                 estimand=f"{unit} equivalents (no counted word)"))
                continue
            per = N[ok] / (mult[ok] * D[ok])
            rs = float(N[ok].sum() / (mult[ok] * D[ok]).sum())

            def both(kind):
                """The estimate of this row under each zero rule: (zeros kept, zeros excluded)."""
                out = []
                for Dz in (D_keep, D_excl):
                    if Dz is None:
                        out.append(np.nan)
                        continue
                    okz = sel & np.isfinite(N) & np.isfinite(Dz) & (Dz > 0)
                    if not okz.any():
                        out.append(np.nan)
                    elif kind == "sum":
                        out.append(n_units * float(N[okz].sum() / (mult[okz] * Dz[okz]).sum()))
                    elif kind == "median":
                        out.append(n_units * float(np.median(N[okz] / (mult[okz] * Dz[okz]))))
                    else:
                        pz = N[okz] / (mult[okz] * Dz[okz])
                        _t, rg, _n = core.tracts(np.zeros(int(okz.sum()), np.int64), w.pos0.to_numpy()[okz], k, S.region_block_bp)
                        out.append(n_units * float(np.median(pd.DataFrame(dict(v=pz, r=rg)).groupby("r").v.median().to_numpy())))
                return dict(estimate_zeros_kept=out[0], estimate_zeros_excluded=out[1])
            br = np.array([N[ok].sum() / (mult[ok] * b[ok]).sum() for b in boots if np.isfinite(b[ok]).all()]) if boots else np.zeros(0)
            disp = dict(word_ratio_q1=float(np.percentile(per, 25)), word_ratio_q3=float(np.percentile(per, 75)),
                        boot_n=int(br.size), boot_sd=float(n_units * br.std()) if br.size else np.nan,
                        boot_lo=float(n_units * np.percentile(br, 2.5)) if br.size else np.nan,
                        boot_hi=float(n_units * np.percentile(br, 97.5)) if br.size else np.nan)
            what = (f"{n_units:g} assembled {unit}s x [words of class '{c}' counted in the reads / (multiplicity in the "
                    f"assembled target x single-copy control depth of the same GC class)]; marker-defined, per haploid "
                    f"genome when the controls are on both homologues; not a validated absolute copy number")
            rows.append(dict(base, estimator="ratio_of_sums", estimate=n_units * rs, ratio=rs, status="ESTIMATED", **disp, **both("sum"),
                             estimand=f"{unit} equivalents, ratio of sums: " + what))
            rm = float(np.median(per))
            rows.append(dict(base, estimator="median_word_ratio", estimate=n_units * rm, ratio=rm, status="ESTIMATED", **disp, **both("median"),
                             estimand=f"{unit} equivalents, median over words: " + what))
            if "pos0" in w:
                pos = w.pos0.to_numpy()[ok]
                _ts, reg, _nv = core.tracts(np.zeros(pos.size, np.int64), pos, k, S.region_block_bp)
                df = pd.DataFrame(dict(v=per, r=reg))
                pr = df.groupby("r").v.median().to_numpy()
                rb = float(np.median(pr))
                zero_share = float((N[ok] == 0).mean())
                rb_base = dict(base)
                if zero_share > 0.5:      # decision 26: array targets where more than half of the words read 0
                    rb_base["qc_flags"] = ";".join([x for x in [base["qc_flags"], "NOT_APPLICABLE_ARRAY_TARGET_MORE_THAN_HALF_WORDS_ZERO"] if x])
                rb_base["share_words_zero"] = round(zero_share, 4)
                rows.append(dict(rb_base, estimator="region_balanced_median", estimate=n_units * rb, ratio=rb, status="ESTIMATED",
                                 **both("region"), n_regions=int(pr.size), region_q1=float(np.percentile(pr, 25)),
                                 region_q3=float(np.percentile(pr, 75)), **disp,
                                 estimand=f"{unit} equivalents, median over regions of the median word ratio "
                                          f"(regions of {S.region_block_bp} start positions): " + what))
    return (pd.DataFrame(rows), pd.concat(diags, ignore_index=True) if diags else pd.DataFrame(),
            pd.concat(sups, ignore_index=True) if sups else pd.DataFrame())
