"""`measure low-call`: calibration of low calls (found and dosage both under a declared cut). Methods: lowcall.py (port of WL174).
Every layer whose input is given runs; a layer without its input is written as NOT_RUN with the missing input, never left out."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import lowcall as LC, ports
from .runrecord import STRICT, Run
from .variability import orderings

EXPERIMENTAL = "[EXPERIMENTAL]"


def _tsv(p, **k):
    """lines that START with # are comments; a # inside a field is text. Quotes are text. A line with # that has the fields of a row is refused:
    it may be a row whose id starts with #, or a row that was switched off"""
    import gzip
    import io
    with (gzip.open if str(p).endswith(".gz") else open)(p, "rt", encoding="utf-8-sig", newline="") as fh:
        lines = list(fh)
    text = io.StringIO("".join(x for x in lines if not x.startswith("#")))
    head = text.readline().rstrip("\r\n").split("\t")
    below = lines[next((i for i, x in enumerate(lines) if not x.startswith("#")), len(lines)) + 1:]
    row = next((x for x in below if x.startswith("#") and len(head) > 1 and x.count("\t") == len(head) - 1), None)
    if row:
        sys.exit(f"{p}: a row below the header starts with #: {row.split(chr(9))[0]}. Take it out, or give an id without # at its start")
    if len(set(head)) != len(head):
        sys.exit(f"{p}: column name twice: {next(c for c in head if head.count(c) > 1)}")
    text.seek(0)
    k.setdefault("quoting", 3)
    return pd.read_csv(text, sep="\t", **k)


def _need(t, cols, what):
    miss = [c for c in cols if c not in t]
    if miss:
        sys.exit(f"{what}: column(s) {', '.join(miss)} missing")


def _wide(path, keys, what):
    """NPZ (arrays `keys`, counts, sample) or TSV (columns `keys`, then one column per sample) -> dict"""
    if str(path).endswith(".npz"):
        z = np.load(path, allow_pickle=False)
        miss = [k for k in (*keys, "counts", "sample") if k not in z]
        if miss:
            sys.exit(f"{what}: array(s) {', '.join(miss)} missing")
        return {**{k: z[k] for k in keys}, "counts": z["counts"], "sample": [str(x) for x in z["sample"]]}
    t = _tsv(path, dtype={"target": str})
    _need(t, keys, what)
    s = [c for c in t.columns if c not in keys]
    return {**{k: t[k].values for k in keys}, "counts": t[s].values, "sample": [str(x) for x in s]}


def _columns(d, samples, what):
    ix = {s: k for k, s in enumerate(d["sample"])}
    miss = [s for s in samples if s not in ix]
    if miss:
        sys.exit(f"{what}: {len(miss)} sample(s) missing, first {miss[0]}")
    return d["counts"][:, [ix[s] for s in samples]]


def _add(sub, report_args):
    p = sub.add_parser("low-call", help="how often does the low-call rule fire without a loss? Controls, word misses, expected low calls, "
                                        "region pattern, inheritance, clusters (port of WL174)")
    p.add_argument("--targets", required=True, help="table target, readable (1/0), single_copy_control (1/0) [, gc, contig, cluster, control_group]; "
                   "control_group = id of a stable multicopy control group")
    p.add_argument("--cells", help="long table target, sample, found, dosage; default: computed from --words and --control-words")
    p.add_argument("--words", help="marker words: target, region, gc, then one count column per sample (TSV), or NPZ target, region, gc, counts, sample")
    p.add_argument("--control-words", dest="control_words", help="single-copy control words: gc, then one count column per sample (TSV or NPZ)")
    p.add_argument("--alternatives", help="table target, alternative: other sequences of the same target (both rows of --targets)")
    p.add_argument("--groups", help="table sample, family [, block]: declared full-sib families; block = pedigree component (labels are permuted inside it)")
    p.add_argument("--sample-col", dest="sample_col", default="sample")
    p.add_argument("--family-col", dest="family_col", default="family")
    p.add_argument("--block-col", dest="block_col", default="block")
    p.add_argument("--found-cut", dest="found_cut", type=float, default=0.2)
    p.add_argument("--dosage-cut", dest="dosage_cut", type=float, default=0.35)
    p.add_argument("--near-all", dest="near_all", type=float, default=0.9, help="a copy low in at least this share of the samples is not variable")
    p.add_argument("--min-class", dest="min_class", type=int, default=500, help="control words needed per GC class")
    p.add_argument("--draws", type=int, default=20000, help="draws per number of regions (expected low calls)")
    p.add_argument("--null-draws", dest="null_draws", type=int, default=500, help="draws per low call (region pattern)")
    p.add_argument("--permutations", type=int, default=2000, help="family permutations")
    p.add_argument("--colow-draws", dest="colow_draws", type=int, default=1000)
    p.add_argument("--control-pairs", dest="control_pairs", type=int, default=200, help="planted controls of the region pattern")
    p.add_argument("--seed", type=int, default=20261222)
    p.add_argument("--out", required=True)


def cmd(a):
    T = _tsv(a.targets, dtype=str, keep_default_na=False)
    _need(T, ["target", "readable", "single_copy_control"], "--targets")
    if T.target.duplicated().any():
        sys.exit("--targets: a target id occurs twice")
    tix = {t: i for i, t in enumerate(T.target)}
    yes = lambda c: T[c].str.lower().isin(["1", "true", "yes"]).values
    readable, control = yes("readable"), yes("single_copy_control")
    col = lambda c: T[c].values if c in T else np.array([""] * len(T), object)
    if not a.cells and not (a.words and a.control_words):
        sys.exit("give --cells, or --words with --control-words")
    layers = []
    note = lambda layer, state, why="": layers.append(dict(layer=layer, state=state, reason=why))
    out, W, reg, samples = {}, None, None, None
    if a.cells:
        c = _tsv(a.cells, dtype={"target": str, "sample": str})
        _need(c, ["target", "sample", "found", "dosage"], "--cells")
        if c.duplicated(["target", "sample"]).any():
            sys.exit("--cells: a target x sample pair occurs twice")
        unknown = ~c.target.isin(tix)
        if unknown.any():
            sys.exit(f"--cells: {c.target[unknown].nunique()} target(s) not in --targets, first {c.target[unknown].iloc[0]}")
        samples = list(dict.fromkeys(c["sample"]))
        i, j = c.target.map(tix).values, c["sample"].map({s: k for k, s in enumerate(samples)}).values
        F, D = np.full((len(T), len(samples)), np.nan), np.full((len(T), len(samples)), np.nan)
        F[i, j], D[i, j] = pd.to_numeric(c.found, errors="coerce"), pd.to_numeric(c.dosage, errors="coerce")
    if a.control_words:
        cw = _wide(a.control_words, ["gc"], "--control-words")
        samples = samples or cw["sample"]
        wd = _wide(a.words, ["target", "region", "gc"], "--words") if a.words else None
        size = int(max(np.max(cw["gc"]), np.max(wd["gc"]) if wd else 0)) + 1
        WM, E, M2, M1, rng_gc = LC.word_miss(_columns(cw, samples, "--control-words"), cw["gc"], samples, a.min_class, size=size)
        out["WORD_MISS"] = WM
        note("word_miss", "RUN")
        if np.isnan(E).any():
            sys.exit("--control-words: a sample has a GC class without any count; remove the sample or lower the number of classes (--min-class)")
        if wd:
            wt = np.array([tix.get(str(t), -1) for t in wd["target"]])
            if (wt < 0).any():
                sys.exit(f"--words: {len(set(np.asarray(wd['target'])[wt < 0]))} target(s) not in --targets")
            C = _columns(wd, samples, "--words")
            o = np.lexsort((wd["region"], wt))
            W = dict(t=wt[o], r=np.asarray(wd["region"])[o], g=np.asarray(wd["gc"], int)[o], c=C[o])
            f_, d_, reg = LC.from_words(W["t"], W["r"], W["g"], W["c"], E, len(T))
            if not a.cells:
                F, D = f_, d_
    else:
        note("word_miss", "NOT_RUN", "--control-words not given")
    rule = dict(found_cut=a.found_cut, dosage_cut=a.dosage_cut)
    low, st = LC.states(F, D, readable, **rule)
    i, j = np.nonzero(np.isfinite(F) | (st != LC.NA))
    cells = pd.DataFrame(dict(target=T.target.values[i], sample=np.array(samples)[j], found=F[i, j], dosage=D[i, j], low_call_state=st[i, j]))
    gc = pd.to_numeric(T["gc"], errors="coerce").values if "gc" in T else None
    if gc is None and reg is not None:
        h = reg["gc_hist"]
        m = np.bincount(reg["region_target"], weights=h @ np.arange(h.shape[1]), minlength=len(T))
        gc = np.where((k := np.bincount(reg["region_target"], weights=reg["n"], minlength=len(T))) > 0, m / np.maximum(k, 1), np.nan)
    if (control & readable).sum() >= 20:
        out["SAMPLE_QC"] = LC.sample_qc(F, D, readable, control, samples, gc, low)
        note("sample_qc", "RUN")
    else:
        note("sample_qc", "NOT_RUN", f"{int((control & readable).sum())} readable single-copy control targets, at least 20 needed")
    Pc = None
    sc, real = control & readable, readable & ~control
    if reg is None:
        note("expected_low", "NOT_RUN", "--words and --control-words not given")
        note("thresholds", "NOT_RUN", "--words and --control-words not given")
    elif sc[reg["region_target"]].sum() < 100 or not real.any():
        for n in ("expected_low", "thresholds"):
            note(n, "NOT_RUN", f"{LC.INSUFFICIENT}: {int(sc[reg['region_target']].sum())} regions on single-copy control targets, at least 100 needed")
    else:
        rng = np.random.default_rng(a.seed)
        Pc, nreg, nw, reff, mc = LC.expected_low(reg["region_target"], reg["n"], reg["hit"], reg["dos"], sc, rng, len(T), draws=a.draws, **rule)
        fs, Ps = LC.sampling_bound(reg["gc_hist"], reg["region_target"], M2, nw, reff, len(T), rng_gc, a.found_cut)
        _, Ph = LC.sampling_bound(reg["gc_hist"], reg["region_target"], M1, nw, reff, len(T), rng_gc, a.found_cut)
        ix = np.flatnonzero(readable & (nreg > 0))
        out["EXPECTED_LOW"] = pd.DataFrame(dict(target=T.target.values[ix], words=nw[ix].astype(int), regions=nreg[ix], regions_effective=reff[ix],
                                                expected_found_sampling_only=fs[ix].mean(1), P_low_sampling_bound_mean=Ps[ix].mean(1), P_low_sampling_bound_one_haplotype_mean=Ph[ix].mean(1),
                                                P_low_control_regions_mean=Pc[ix].mean(1), P_low_control_regions_max=Pc[ix].max(1), expected_low_samples=Pc[ix].sum(1),
                                                P_any_low=1 - np.prod(1 - Pc[ix], 1), observed_low_samples=low[ix].sum(1)))
        out["EXPECTED_LOW_BY_REGIONS"] = mc
        cells["P_low_control_regions"] = Pc[i, j]
        note("expected_low", "RUN")
        Fp, Dp = LC.pseudo_copies(reg["region_target"], reg["n"], reg["hit"], reg["dos"], sc, real, gc, nw, nreg, rng)
        out["THRESHOLD_REPORT"] = LC.thresholds(F, D, sc, real, Fp, Dp, rule)
        note("thresholds", "RUN")
    lt = low & ~control[:, None]
    L = pd.DataFrame(dict(zip(("target_index", "sample_index"), np.nonzero(lt))))
    L.insert(0, "target", T.target.values[L.target_index])
    L.insert(1, "sample", np.array(samples)[L.sample_index])
    L["found"], L["dosage"] = F[L.target_index, L.sample_index], D[L.target_index, L.sample_index]
    key = ["target_index", "sample_index"]
    add = lambda t: L.merge(t, on=key, how="left", validate="1:1")
    if W is None:
        note("region_pattern", "NOT_RUN", "--words and --control-words not given")
    elif not len(L):
        note("region_pattern", "RUN", "no low call")
    else:
        L = add(LC.patterns(W["t"], W["r"], W["g"], W["c"], E, low, L[key].values, a.seed, a.null_draws))
        pc = LC.pattern_controls(W["t"], W["r"], W["g"], W["c"], E, low, a.control_pairs, a.seed, a.null_draws)
        out["REGION_PATTERN_CONTROLS"] = pc
        bad = pc[pc.state != "pass"]
        L["pattern_controls"] = "pass" if not len(bad) else "NOT PASSED: " + "; ".join(f"{r.control} {r.state}" for r in bad.itertuples())
        note("region_pattern", "RUN" if not len(bad) else "RUN, CONTROLS NOT PASSED", "" if not len(bad) else "see REGION_PATTERN_CONTROLS.tsv; read the states as descriptive")
    if a.alternatives and len(L):
        al = _tsv(a.alternatives, dtype=str)
        _need(al, ["target", "alternative"], "--alternatives")
        bad = set(al.target) | set(al.alternative)
        bad = sorted(bad - set(tix))
        if bad:
            sys.exit(f"--alternatives: {len(bad)} id(s) not in --targets, first {bad[0]}")
        links = {}
        for t, x in zip(al.target, al.alternative):
            if t != x and readable[tix[x]]:
                links.setdefault(tix[t], []).append(tix[x])
        r = LC.alternative_recovery(lt, links, F, D, **rule)
        if "best_alternative_index" in r:
            k = r.pop("best_alternative_index")
            r["best_alternative"] = [T.target.values[int(x)] if pd.notna(x) else "" for x in k]
        L = add(r)
        note("alternative_words", "RUN")
    else:
        note("alternative_words", "NOT_RUN", "--alternatives not given" if not a.alternatives else "no low call")
    fam = None
    if a.groups:
        g = _tsv(a.groups, dtype=str, keep_default_na=False)
        _need(g, [a.sample_col, a.family_col], "--groups")
        g = g.drop_duplicates(a.sample_col).set_index(a.sample_col).reindex(samples)
        if g[a.family_col].isna().any():
            sys.exit(f"--groups: {int(g[a.family_col].isna().sum())} sample(s) missing, first {g.index[g[a.family_col].isna()][0]}")
        fam = list(g[a.family_col])
        blk = list(g[a.block_col]) if a.block_col in g else None
    if fam is None or not len(L):
        note("inheritance", "NOT_RUN", "--groups not given" if fam is None else "no low call")
    else:
        L = add(LC.inheritance(lt, D, fam, blk, a.seed, a.permutations, near_all=a.near_all))
        nc = LC.fake_family_rate(lt, D, fam, blk, a.seed, max(200, a.permutations // 4))
        out["INHERITANCE_CONTROLS"] = nc
        note("inheritance", "RUN" if (nc.state == "pass").all() else "RUN, CONTROLS NOT PASSED", ("" if blk else "no block column: families permuted over all samples"))
    if "contig" in T and len(L):
        t = LC.colowness(lt, col("contig"), a.seed, a.colow_draws)
        t.insert(0, "target", T.target.values[t.pop("target_index")])
        out["COLOWNESS"] = t
        note("colowness", "RUN")
    else:
        note("colowness", "NOT_RUN", "no column contig in --targets" if "contig" not in T else "no low call")
    cl, cg = np.where(readable, col("cluster"), ""), np.where(readable, col("control_group"), "")
    if not (cl != "").any() or not (cg != "").any():
        note("clusters", "NOT_RUN", "columns cluster and control_group in --targets needed (readable targets)")
    else:
        rng = np.random.default_rng([a.seed, 7])
        q = LC.control_copy_rate(low[cg != ""], cg[cg != ""], rng, a.near_all)
        out["CONTROL_COPY_RATE"] = pd.DataFrame([q])
        nw_ = np.bincount(W["t"], minlength=len(T)).astype(float) if W is not None else None
        C = LC.clusters(low, cl, cg, q["q_copy"], q["q_up95"], None if nw_ is None else np.where(nw_ > 0, nw_, np.nan), a.near_all, extra_cell_p=Pc)
        out["CLUSTERS"] = C
        out["CLUSTER_COHORT_TEST"] = LC.cohort_test(C, fam or [""] * len(samples), q["q_copy"], q["q_up95"], len(samples), rng)
        out["PSEUDO_CLUSTERS"] = pd.DataFrame([LC.pseudo_clusters(low, cg, C.readable_copies.tolist(), rng, near_all=a.near_all)])
        note("clusters", "RUN", "" if fam else "no families: samples redrawn one by one")
    run = Run("low-call", a.out, dict(targets=a.targets, cells=a.cells, words=a.words, control_words=a.control_words, alternatives=a.alternatives, groups=a.groups),
              {k: v for k, v in vars(a).items() if k not in ("out", "mcmd", "targets", "cells", "words", "control_words", "alternatives", "groups", "cmd")}, EXPERIMENTAL)
    run.extra = ["# a low call is a call of the declared rule, not a deletion; no table here assigns a mechanism", "# P values: smallest possible value 1 / (draws + 1)"]
    if "consistent_inheritance" in L:
        n_, y_ = int((~L.consistent_inheritance.str.startswith("not testable")).sum()), int((L.consistent_inheritance == "yes").sum())
        run.extra.append(f"# inheritance: {y_} of {n_} testable low calls are 'yes'; about {.05 * n_:.3g} would be 'yes' by chance (measured with exchanged families: INHERITANCE_CONTROLS). In small families 'yes' means not excluded")
    if "CONTROL_COPY_RATE" in out:
        run.extra.append("# clusters: quote the rate per copy (q_copy, q_up95), not per copy and sample: low calls recur in the same copies, so the cells are not independent")
    tested = lambda c, t=L: int(t[c].notna().sum()) if c in t else 0
    run.warn_draws(a.null_draws, tested("P_region"), alpha=.05 * STRICT, what="region pattern, q_region and q_word")
    if tested("share_P_le_0_01", out.get("REGION_PATTERN_CONTROLS", L)):
        run.warn_draws(a.null_draws, 1, alpha=.01, corrected=False, what="planted controls of the region pattern, share of P <= 0.01")
    if tested("P_alternative"):
        refs = (~lt).sum(1)[L.target_index[L.P_alternative.notna()]]
        few = refs[refs < 19]
        run.warn_draws(few, len(few), corrected=False, what=f"alternative words, {len(few)} of {len(refs)} low calls (each sample without a low call at the target is one draw)")
    if "consistent_inheritance" in L:
        run.warn_draws(a.permutations, (~L.consistent_inheritance.str.startswith("not testable")).sum(), orderings(LC._fam_index(fam)[0], blk), alpha=.025 * STRICT, corrected=False,
                       what="inheritance, smaller of P_count and P_dosage")
    if "COLOWNESS" in out:
        run.warn_draws(a.colow_draws, (out["COLOWNESS"].locus_or_sample != "not testable").sum(), alpha=.05 * STRICT, corrected=False, what="shared low samples (COLOWNESS)")
    lay = pd.DataFrame(layers)
    run.write(lay, "LAYERS.tsv")
    run.write(cells, "CELLS.tsv")
    run.write(L.drop(columns=key), "LOW_CALLS.tsv")
    for k, t in out.items():
        run.write(t, k + ".tsv")
    run.close()
    print(f"low calls: {int(lt.sum())} on {int(lt.any(1).sum())} targets; controls: {int((low & control[:, None]).sum())} low of {int((np.isfinite(F) & sc[:, None]).sum())} cells")
    print(lay.to_string(index=False))


ports.register("low-call", _add, cmd)
