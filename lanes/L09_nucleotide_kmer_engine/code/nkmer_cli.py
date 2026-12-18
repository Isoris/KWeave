"""nkmer command line (F-C07). Run with no argument = self-test on the synthetic fixture.

  python nkmer_cli.py                      self-test: fixture -> discover -> count synthetic reads -> dosage -> PASS / FAIL
  python nkmer_cli.py discover   ...       Layer 2: marker catalogue of a target table against a reference (no reads)
  python nkmer_cli.py dosage     ...       Layer 3: same arguments + --reads sample=file[,file]; counts only missing markers
  python nkmer_cli.py profile    ...       Layer 1: multi-k similarity of the sequences of a FASTA
  python nkmer_cli.py spectrum   ...       Layer 1: multiplicity spectrum of all k-mers of a (small) FASTA
  python nkmer_cli.py throughput           measured speed on a synthetic sequence
  python nkmer_cli.py settings             the one settings block (existing values vs proposals)
  python nkmer_cli.py states     ...       result states + class notes + CC-aware report from a metrics table (no reads)
  python nkmer_cli.py export     ...       GWAS / QTL exports (VCF, long TSV, matrices, annotation, covariates, sets);
                                           --family-membership + --membership-registry: registered family membership
  python nkmer_cli.py gate       ...       gate table C01-C19 of one fish from stored tables (computes C11-C18; C01-C10 /
                                           C19 carried from a stored ledger or declared; no input = NOT_RUN, never PASS)
  python nkmer_cli.py followup   ...       counting pass of the default follow-up (tiling words + kept records) and its tables
  python nkmer_cli.py cram-plan  ...       the samtools command of a CRAM source (dry mode; runs nothing)
  python nkmer_cli.py control-matrix       the 19 controls;  rebuild ...: panel on another assembly version;  crosshap ...
  python nkmer_cli.py maturity   [--out F] [--markdown]   maturity label of every step, export and command

CRAM: `dosage --cram sample=file.cram --cram-reference ref.fa [--samtools path]` decodes the file with a native samtools
(full decode, no WSL; the header @SQ lines are checked against ref.fa.fai first). [EXPERIMENTAL] step:count_cram_native.

Every command prints its maturity label ([TESTED] / [EXPERIMENTAL] / [METHOD NOT YET CORRECT]); a step labelled
[METHOD NOT YET CORRECT] raises a run-time warning (nkmer/maturity.py).

Since nkmer 0.4.0 `dosage` also writes, by default, the result state of every level x group (RESULT_STATE_*.tsv,
CC_REPORT_*.tsv, FOLLOWUP_*.tsv) and the exports (export/); --no-states gives the 0.3.0 outputs only. The 0.3.0 files
(sample_copy_estimates.tsv, marker_counts.tsv, control_depth.tsv, mixture_components.tsv) are unchanged.

Arguments the tool resolves by itself: --reference (argument, else NKMER_REFERENCE, else "reference" in
nkmer_paths.json next to this file), --exclude-bed / --exclude-fasta (argument, else the paths file), --cache-dir
(argument, else NKMER_CACHE, else the paths file, else the D: default of the settings block), --k (settings), --out
(a dated folder under the cache directory). What it cannot guess (--targets, --reads) it asks for by name.
No real read set is opened unless the user passes --reads / --bam.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import nkmer  # noqa: E402
from nkmer import core, fixture  # noqa: E402
from nkmer.settings import PROPOSED_SETTINGS, Settings, default_cache_dir  # noqa: E402

PATHS_FILE = os.path.join(HERE, "nkmer_paths.json")


def _paths():
    if os.path.exists(PATHS_FILE):
        with open(PATHS_FILE) as fh:
            return json.load(fh)
    return {}


def _resolve(args):
    """Fill the arguments that can be found; say where each value came from."""
    p = _paths()
    src = {}

    def pick(name, env=None, default=None):
        v = getattr(args, name, None)
        if v:
            src[name] = "argument"
            return v
        if env and os.environ.get(env):
            src[name] = f"environment {env}"
            return os.environ[env]
        if p.get(name):
            src[name] = "nkmer_paths.json"
            return p[name]
        if default is not None:
            src[name] = "settings default"
        return default

    args.reference = pick("reference", "NKMER_REFERENCE")
    # a reference taken from the paths file is the approved one: the panel is bound to its sha256
    args.approved_sha = p.get("reference_sha256") if src.get("reference") == "nkmer_paths.json" else None
    hap = dict(x.split("=", 1) for x in (getattr(args, "haplotype", None) or []))
    args.haplotypes = hap or (p.get("haplotypes") if src.get("reference") == "nkmer_paths.json" else None) or None
    bg = getattr(args, "background", None) or (p.get("background") if args.haplotypes else None) or "own"
    args.background = bg if bg in ("own", "all") else tuple(bg.split(",")) if isinstance(bg, str) else tuple(bg)
    args.cache_dir = pick("cache_dir", "NKMER_CACHE", default_cache_dir())
    args.exclude_bed = pick("exclude_bed") or []
    args.exclude_fasta = pick("exclude_fasta") or []
    if not getattr(args, "out", None):
        args.out = os.path.join(args.cache_dir, "runs", f"{args.cmd}_{datetime.date.today().isoformat()}")
        src["out"] = "dated folder under the cache directory"
    for k_, v in src.items():
        print(f"[resolve] {k_} = {getattr(args, k_)}  ({v})")
    if os.path.splitdrive(os.path.abspath(args.cache_dir))[0].upper() == "F:" or \
            os.path.splitdrive(os.path.abspath(args.out))[0].upper() == "F:":
        print("[warning] cache / output on F: (nearly full): prefer a D: folder")
    return args


def _default_controls(args):
    """Controls that run by default (WL142 MS25; kweave_measure.controls). Before any counting: the plan of every
    control (RUN / NOT_RUN / NOT_APPLICABLE) for this target table; NEG- absent words are added when the table has no
    NEGATIVE rows; a table without single-copy controls is refused unless C01 is switched off with a reason.
    --no-gc-match switches C01 off (stated in every header; maturity [EXPERIMENTAL])."""
    from kweave_measure import controls as CT
    try:
        sw = CT.parse_switches(getattr(args, "no_control", None))
    except ValueError as e:
        sys.exit(str(e))
    if getattr(args, "no_gc_match", False):
        sw.setdefault("C01", "--no-gc-match: the normaliser is not GC-matched")
    t = pd.read_csv(args.targets, sep="\t", comment="#", dtype=str).fillna("")
    arr = tuple(x for x in (getattr(args, "array_classes", None) or "").split(",") if x)
    plan, errors, actions = CT.plan_default_controls(t, sw, getattr(args, "min_control_sets", 2), arr)
    if errors:
        sys.exit("default controls: " + "; ".join(errors))
    os.makedirs(args.out, exist_ok=True)
    statement = ""
    if "add_neg_absent" in actions:
        args.targets, args.targets_fasta, statement = CT.add_neg_absent(args.targets, args.targets_fasta,
                                                                        os.path.join(args.out, "default_controls"))
        print(f"[controls] {statement}")
    head = CT.plan_header(plan) + ([f"# {statement}"] if statement else [])
    with open(os.path.join(args.out, "CONTROL_PLAN.tsv"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(head) + "\n")
        plan.to_csv(fh, sep="\t", index=False)
    for line in head:
        print(f"[controls] {line[2:]}")
    args.control_plan = plan
    return plan


def _catalogue(args):
    if not args.targets:
        sys.exit("discover / dosage need --targets <target table .tsv> (format: target_definitions/TARGET_TABLE_TEMPLATE.tsv); "
                 "this cannot be guessed")
    if not args.reference:
        sys.exit("no reference: give --reference <fasta>, set NKMER_REFERENCE, or fill 'reference' in nkmer_paths.json")
    S = Settings()
    _default_controls(args)
    tset = nkmer.TargetSet.from_tsv(args.targets, reference=args.reference, fasta=args.targets_fasta)
    extra = dict(x.split("=", 1) for x in (args.extra_reference or []))
    cat = nkmer.discover(tset, k=args.k or S.k, reference=args.reference, cache_dir=args.cache_dir,
                         exclude_fasta=args.exclude_fasta, exclude_bed=args.exclude_bed, extra_references=extra,
                         settings=S, near_match_reference=args.near_match_reference, log=print,
                         haplotypes=args.haplotypes, background=args.background if args.haplotypes else "own",
                         approved_reference_sha256=args.approved_sha)
    print(f"panel version {cat.panel_version} (reference sha256 {cat.manifest['reference_sha256']})")
    return cat, S


def cmd_discover(args):
    args = _resolve(args)
    cat, _S = _catalogue(args)
    cat.write(args.out)
    print(cat.markers.status.value_counts().to_string())
    print(f"wrote {args.out}")


def cmd_dosage(args):
    args = _resolve(args)
    if not args.reads and not args.bam and not args.cram:
        sys.exit("dosage needs --reads sample=file[,file] (FASTA / FASTQ, .gz accepted), --bam sample=file or --cram sample=file")
    S0 = Settings()
    pol = nkmer.ReadPolicy(args.min_base_quality, S0.drop_flags, not args.drop_duplicates, args.pair_policy)
    crams = _cram_sources(args, pol)            # checked BEFORE the catalogue: samtools, reference + .fai, files
    _assembly(args)      # N8: a reference without its --assembly-version is refused before any counting, not after
    cat, S = _catalogue(args)
    cat.write(args.out)
    kmers = cat.markers.kmer_int.to_numpy()
    est, mc, cd, met = [], [], [], []
    print(f"read policy: {pol.key()}")
    sources = [(s, nkmer.FastxSource(f.split(","), sample=s, policy=pol, read_source="full")) for s, f in (x.split("=", 1) for x in args.reads or [])]
    sources += [(s, nkmer.BamSource(f, sample=s, policy=pol, read_source="full")) for s, f in (x.split("=", 1) for x in args.bam or [])]
    sources += crams
    for sample, src in sources:
        counts, _rep = nkmer.count_reads(kmers, cat.k, src, cache_dir=args.cache_dir, source_id=src.source_id,
                                         target_set_hash=cat.targets.hash(), settings=S, log=print, policy=pol,
                                         panel_version=cat.panel_version)
        res = nkmer.estimate_dosage(cat, counts, sample, S, gc_matched=not args.no_gc_match,
                                    ploidy_factor=args.ploidy_factor)
        est.append(res.estimates); mc.append(res.marker_counts); cd.append(res.control_depth)
        if not args.no_states:
            met.append(nkmer.metrics_from_catalogue(cat, counts, sample, settings=S, gc_matched=not args.no_gc_match,
                                                    ploidy_factor=args.ploidy_factor, policy=pol.key()))
    E = pd.concat(est)
    plan = getattr(args, "control_plan", None)
    off = plan[plan.state == "NOT_RUN"] if plan is not None else pd.DataFrame(columns=["control_id"])
    # rule 11: the normalisation is named in every row; a switched-off default lowers the maturity of the row
    E["normalisation"] = ("not GC-matched (--no-gc-match) [EXPERIMENTAL]" if args.no_gc_match
                          else "GC-matched single-copy control depth (ratio of sums)")
    E["default_controls_not_run"] = ",".join(off.control_id) if len(off) else ""
    E["controls_maturity"] = "[EXPERIMENTAL] (a default control did not run; CONTROL_PLAN.tsv)" if len(off) else ""
    nkmer.DosageResult(E, pd.concat(mc), pd.concat(cd)).write(args.out)
    if met:
        _states_and_exports(pd.concat(met, ignore_index=True), args, estimates=pd.concat(est), cat=cat)
    print(pd.concat(est)[["sample", "level", "group", "estimator", "estimate", "n_regions", "n_tracts", "status", "qc_flags"]].to_string(index=False))
    print(f"wrote {args.out}")


def _pairs(values, what):
    out = []
    for x in values or []:
        if "=" not in x:
            sys.exit(f"{what} {x!r}: give sample=file")
        out.append(tuple(x.split("=", 1)))
    return out


def _cram_sources(args, pol, require_sorted=False):
    """[(sample, CramSource)] of --cram sample=file (native samtools route, full decode). Everything is checked before a
    record is read: the reference the CRAMs were aligned to (--cram-reference, with .fai), samtools, each file."""
    crams = _pairs(getattr(args, "cram", None), "--cram")
    if not crams:
        return []
    from nkmer.cramsource import CramSource, SamtoolsNotFoundError, check_reference_files
    from nkmer import maturity as MT
    MT.announce("step:count_cram_native")
    try:
        ref = check_reference_files(getattr(args, "cram_reference", None))
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"--cram: {e}")
    out = []
    for s, f in crams:
        src = CramSource(f, reference=ref, sample=s, policy=pol, mode="full", launcher="native",
                         samtools=getattr(args, "samtools", None) or "samtools", samtools_threads=getattr(args, "samtools_threads", 2))
        try:
            argv = src.preflight()
        except (SamtoolsNotFoundError, FileNotFoundError, ValueError) as e:
            sys.exit(f"--cram {s}: {e}")
        print(f"[cram] {s}: {' '.join(argv)}  (header @SQ checked against {ref}.fai before any record is counted)")
        out.append((s, src))
    return out


def _assembly(args):
    """(assembly, assembly_version, frame, source) of the exports: --assembly-version, else NKMER_ASSEMBLY_VERSION, else
    nkmer_paths.json (the version of its default reference). Printed with its source (D6 of the verify pass)."""
    p = _paths()
    ref = getattr(args, "reference", None)
    default_ref = p.get("reference")
    other_ref = bool(ref) and not (default_ref and os.path.normcase(os.path.abspath(ref)) == os.path.normcase(os.path.abspath(default_ref)))
    if other_ref and not getattr(args, "assembly_version", None):
        # N8 (re-verify 12 Dec 2026): the version of the default reference is never written for another reference
        raise SystemExit(f"--reference {ref} is not the default reference of nkmer_paths.json ({default_ref}): give --assembly-version "
                         "(the version of THIS reference); the export does not guess it")
    if getattr(args, "assembly_version", None):
        v, src = args.assembly_version, "argument --assembly-version"
    elif os.environ.get("NKMER_ASSEMBLY_VERSION"):
        v, src = os.environ["NKMER_ASSEMBLY_VERSION"], "environment NKMER_ASSEMBLY_VERSION"
    elif p.get("assembly_version"):
        v, src = p["assembly_version"], "nkmer_paths.json (version of the default reference)"
    else:
        v, src = "", "not given"
    print(f"[resolve] assembly_version = {v or 'NOT GIVEN'}  ({src})")
    return p.get("assembly", "fClaHyb"), v, p.get("frame", ""), src


def _export_kw(args):
    """Selection, gate and provenance arguments shared by `dosage`, `states` and `export`."""
    sel = {k_: getattr(args, k_) for k_ in ("policy", "estimator", "control_set") if getattr(args, k_, None)}
    asm, ver, frame, src = _assembly(args)
    inputs = [(role, getattr(args, a)) for role, a in (("metrics", "metrics"), ("state rows", "states"), ("estimate rows", "estimates"),
                                                       ("annotation", "annotation"), ("pedigree / fish covariates", "pedigree"),
                                                       ("control gate", "gate")) if getattr(args, a, None)]
    p = _paths()
    ref = getattr(args, "reference", None)
    is_default = bool(ref) and p.get("reference") and os.path.normcase(os.path.abspath(ref)) == os.path.normcase(os.path.abspath(p["reference"]))
    binding = {k_: getattr(args, k_) for k_ in ("run_id", "count_store_md5", "panel_md5") if getattr(args, k_, None)}
    return dict(selection=sel or None, gate=getattr(args, "gate", None), gate_rule=getattr(args, "gate_rule", None) or "withhold_failed",
                assembly=asm, assembly_version=ver, frame=frame, assembly_version_source=src, inputs=inputs,
                command="nkmer_cli.py " + " ".join(sys.argv[1:]), reference=ref or None,
                reference_sha256=(p.get("reference_sha256", "") if is_default else ""), binding=binding or None,
                pedigree_fish_column=getattr(args, "pedigree_fish_column", None),
                require_bound_gate=getattr(args, "require_bound_gate", True))


def _states_and_exports(metrics, args, estimates=None, cat=None):
    """Default step after the dosage rows: result states, class notes, CC-aware report, follow-up bookkeeping, exports."""
    from nkmer import report as RP, export as EX
    read = lambda p: pd.read_csv(p, sep="\t", comment="#") if p else None
    out = RP.result_report(metrics, depth=read(getattr(args, "depth", None)), junction=read(getattr(args, "junction", None)),
                           pedigree=getattr(args, "pedigree", None))
    paths = RP.write_report(out, args.out)
    print(out["summary"].to_string(index=False))
    if len(out["not_followed"]):
        print(f"{len(out['not_followed'])} row(s) in a trigger state were not followed: {os.path.basename(paths['not_followed'])} gives the reason of each")
    ann = read(getattr(args, "annotation", None))
    if ann is None and cat is not None:
        ann = EX.annotation_from_targets(cat.targets, cat.levels)
    fai = core.read_fai(args.reference) if getattr(args, "reference", None) else None
    kw = _export_kw(args)
    if cat is not None:
        kw["inputs"] = kw["inputs"] + [("target table", args.targets)]
    ex = EX.export_all(os.path.join(args.out, "export"), states=out["states"], estimates=None, annotation=ann,
                       pedigree=getattr(args, "pedigree", None), k=getattr(cat, "k", None) or Settings().k,
                       panel_version=getattr(cat, "panel_version", ""), contig_lengths={c: v[0] for c, v in fai.items()} if fai else None,
                       version=nkmer.__version__,
                       input_maturity=["step:result_state_generic_catalogue_path"] if cat is not None else [], **kw)
    print(f"wrote result states to {args.out} and exports to {os.path.dirname(ex['long'])}")
    if "vcf" not in ex:
        print("no VCF written: no feature has coordinates on one contig (see vcf_not_exported.tsv and EXPORT_MANIFEST.json)")
    return out, ex


def cmd_states(args):
    if not args.metrics:
        sys.exit("states needs --metrics <table of result_state.target_metrics / metrics_from_catalogue rows (.tsv)>")
    args.out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.metrics)), f"result_states_{datetime.date.today().isoformat()}")
    _states_and_exports(pd.read_csv(args.metrics, sep="\t", comment="#"), args)


def cmd_export(args):
    from nkmer import export as EX
    if not args.states and not args.estimates:
        sys.exit("export needs --states <RESULT_STATE_per_fish_x_target.tsv> and / or --estimates <sample_copy_estimates.tsv>")
    read = lambda p: pd.read_csv(p, sep="\t", comment="#", na_values=["NA"], keep_default_na=True) if p else None
    src = args.states or args.estimates
    args.out = args.out or os.path.join(os.path.dirname(os.path.abspath(src)), "export")
    fai = core.read_fai(args.reference) if args.reference else None
    fm = None
    if args.family_membership or args.membership_registry:
        if not (args.family_membership and args.membership_registry):
            sys.exit("--family-membership needs --membership-registry (and the reverse): membership is read only from a registered, "
                     "id-keyed table (registry columns path, md5, copy_column, family_column, id_space, membership_basis, method_reference)")
        from nkmer import membership as MB
        try:
            fm = MB.load_family_membership(args.family_membership, registry=args.membership_registry,
                                       registry_md5=args.membership_registry_md5)
        except ValueError as e:
            sys.exit(f"--family-membership refused: {e}")
        print(f"[membership] {args.family_membership}: {len(fm)} rows (registry {args.membership_registry})")
    extra = dict(membership_min_share=args.membership_min_share) if args.membership_min_share is not None else {}
    ex = EX.export_all(args.out, states=read(args.states), estimates=read(args.estimates), annotation=read(args.annotation),
                       pedigree=args.pedigree, k=args.k or Settings().k, contig_lengths={c: v[0] for c, v in fai.items()} if fai else None,
                       min_fish=args.min_fish, version=nkmer.__version__, dosage_ranges=args.dosage_ranges, family_membership=fm,
                       **extra, **_export_kw(args))
    for k_, v in ex.items():
        print(f"{k_}\t{v}")
    if "vcf" not in ex:
        print("no VCF written: no feature has coordinates on one contig (see vcf_not_exported.tsv and EXPORT_MANIFEST.json)")


def cmd_maturity(args):
    from nkmer import maturity as MT
    t = MT.table()
    if args.out:
        t.to_csv(args.out, sep="\t", index=False, lineterminator="\n")
        print(f"wrote {args.out}")
    print(MT.markdown_table() if args.markdown else t[["key", "maturity", "reason"]].to_string(index=False))


def cmd_profile(args):
    seqs = core.read_fasta_dict(args.fasta)
    ks = [int(x) for x in args.ks.split(",")]
    df = nkmer.profile_matrix(seqs, ks)
    if args.out:
        df.to_csv(args.out, sep="\t", index=False, lineterminator="\n")
    print(df.to_string(index=False))


def cmd_spectrum(args):
    mb = os.path.getsize(args.fasta) / 1e6
    if mb > args.max_mb:
        sys.exit(f"{args.fasta} is {mb:.0f} MB: a whole-genome k-mer table is a production run, not started here "
                 f"(limit --max-mb {args.max_mb}; use an external counter for a ~1 Gb genome)")
    df = nkmer.reference_spectrum(lambda: core.iter_fasta(args.fasta), args.k or Settings().k, args.buckets)
    if args.out:
        df.to_csv(args.out, sep="\t", index=False, lineterminator="\n")
    print(df.to_string(index=False))


def throughput(mb=4.0, k=31, n_markers=200_000, seed=7):
    """Speed on a random synthetic sequence: k-mer generation alone, and a full scan against n_markers candidates."""
    rng = np.random.default_rng(seed)
    n = int(mb * 1e6)
    codes = rng.integers(0, 4, n, dtype=np.uint8)
    km, ok = core.canonical_kmers(codes, k)
    cand = np.unique(np.concatenate([rng.choice(km, n_markers // 2, replace=False),
                                     rng.integers(0, 1 << 62, n_markers // 2, dtype=np.uint64)]))
    del km, ok
    t = time.perf_counter()
    idx = core.KmerIndex(cand)
    t_idx = time.perf_counter() - t
    raw = np.frombuffer(b"ACGT", np.uint8)[codes].tobytes()
    reads = [raw[i:i + 150] for i in range(0, n, 150)]

    def best(fn, rep=3):
        b = 1e9
        for _ in range(rep):
            t0 = time.perf_counter()
            fn()
            b = min(b, time.perf_counter() - t0)
        return b

    out = dict(sequence_mb=mb, k=k, n_candidates=int(cand.size), index_build_s=round(t_idx, 3),
               threads_default=core.DEFAULT_THREADS)
    out["kmer_generation_1_thread_mb_per_s"] = round(mb / best(
        lambda: [core.canonical_kmers(codes[s:s + 1_000_000 + k - 1], k) for s in range(0, n, 1_000_000)]), 1)
    hits = {}
    for th in sorted({1, core.DEFAULT_THREADS}):
        def scan():
            res = core.ScanResult(len(idx))
            core.scan_codes(codes, k, idx, res, 0, True, threads=th)
            hits[th] = int(res.counts.sum())
        out[f"reference_scan_{th}_thread_mb_per_s"] = round(mb / best(scan), 1)
        out[f"read_count_{th}_thread_mb_per_s"] = round(len(reads) * 150 / 1e6 / best(
            lambda: core.count_read_stream(reads, k, idx, threads=th)), 1)
    assert len(set(hits.values())) == 1, "thread count changed the result"
    out["hits"] = hits[1]
    return out


def cmd_throughput(args):
    r = throughput(args.mb, args.k or 31, args.markers)
    for k_, v in r.items():
        print(f"{k_}\t{v}")
    th = r["threads_default"]
    print(f"projection (arithmetic, not a run): one pass over a 988-Mb haplotype = "
          f"{988 / r[f'reference_scan_{th}_thread_mb_per_s'] / 60:.1f} min; a 10-Gb read set (~10x of one fish) = "
          f"{10000 / r[f'read_count_{th}_thread_mb_per_s'] / 60:.0f} min, with {th} threads on this machine")


def cmd_settings(_args):
    for k_, (v, origin, note) in PROPOSED_SETTINGS.items():
        print(f"{k_}\t{v}\t{origin}\t{note}")


def selftest(workdir=None, keep=False, verbose=True):
    """Fixture end to end. Returns (ok, table of expected vs observed). Synthetic only: not a production result."""
    tmp = workdir or tempfile.mkdtemp(prefix="nkmer_selftest_")
    say = print if verbose else (lambda *_a: None)
    fx = fixture.build_fixture(os.path.join(tmp, "fixture"))
    cache = os.path.join(tmp, "cache")
    cat = nkmer.discover(fx.targets, reference=fx.reference, cache_dir=cache, exclude_fasta=fx.exclude_fasta,
                         exclude_bed=fx.exclude_bed, log=say)
    cat2 = nkmer.discover(fx.targets, reference=fx.reference, cache_dir=cache, exclude_fasta=fx.exclude_fasta,
                          exclude_bed=fx.exclude_bed, log=say)
    rows = [dict(check="cache reuse: second discover counts nothing", expected=0,
                 observed=cat2.cache_reports[0].n_counted, ok=cat2.cache_reports[0].n_counted == 0)]
    kmers = cat.markers.kmer_int.to_numpy()
    for sample, truth in fx.truth.items():
        counts, _ = nkmer.count_reads(kmers, cat.k, lambda s=sample: fixture.simulate_reads(fx, s), cache_dir=cache,
                                      source_id="fixture|" + sample, log=say, read_source="full")
        e = nkmer.estimate_dosage(cat, counts, sample).estimates
        for (lv, g), v in truth.items():
            r = e[(e.level == lv) & (e.group == g)].iloc[0]
            if lv == "copy":
                ok = abs(r.estimate - v) <= fixture.COPY_ABS_TOL
            else:
                tol = fixture.GC_REL_TOL if sample == "POS-gcbias" else fixture.DOSAGE_REL_TOL
                ok = abs(r.estimate - v) <= tol * v
            rows.append(dict(check=f"{sample} {lv}:{g} ({r.estimator})", expected=v, observed=round(float(r.estimate), 3),
                             status=r.status, ok=bool(ok)))
    df = pd.DataFrame(rows)
    ok = bool(df.ok.all())
    if verbose:
        print(df.to_string(index=False))
        print(f"tolerances (fixture): group dosage +-{fixture.DOSAGE_REL_TOL:.0%}, copy value +-{fixture.COPY_ABS_TOL}, "
              f"GC-biased sample +-{fixture.GC_REL_TOL:.0%}")
        print("SELF-TEST " + ("PASS" if ok else "FAIL") + "  (synthetic fixture; not a production result)")
    if not keep and not workdir:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    return ok, df


def cmd_cram_plan(args):
    """Dry mode of the CRAM / BAM source: the exact samtools command, nothing is run (no WSL from here)."""
    import json as _json
    regs = None
    if args.regions_bed:
        fai = nkmer.core.read_fai(args.reference)
        regs = nkmer.merge_regions(nkmer.core.read_bed(args.regions_bed), args.pad, {c: v[0] for c, v in fai.items()}, list(fai))
    pol = nkmer.ReadPolicy(0, int(args.drop_flags, 0), True, "both", int(args.require_flags, 0))
    src = nkmer.CramSource(args.file, reference=args.reference, sample=args.sample, policy=pol, mode="regions" if regs else "full",
                           regions=regs, include_unmapped=args.unmapped, regions_bed=(args.regions_bed + ".merged.bed") if regs else None,
                           samtools_threads=args.samtools_threads)
    print(_json.dumps(src.dry_run(write_bed=bool(regs)), indent=1))


def cmd_control_matrix(args):
    m = nkmer.control_matrix()
    if args.out:
        m.to_csv(args.out, sep="\t", index=False, lineterminator="\n")
    print(m.to_string(index=False))


def cmd_rebuild(args):
    cat, comp = nkmer.rebuild(args.targets, args.reference, old_reference=args.old_reference, old_panel_dir=args.old_panel, mask_bed=args.mask_bed,
                              out_dir=args.out, k=args.k, cache_dir=args.cache_dir, near_match=False, targets_fasta=args.targets_fasta,
                              haplotypes=dict(x.split("=", 1) for x in args.haplotype) if args.haplotype else None)
    print("panel version", cat.panel_version, "reference sha256", cat.manifest["reference_sha256"])
    if comp is not None:
        print(comp["counts"].to_string(index=False))


def _kv(values, what):
    out = {}
    for x in values or []:
        if "=" not in x:
            sys.exit(f"{what} {x!r}: give CONTROL=reason (e.g. C19='no long reads for this fish')")
        k_, v = x.split("=", 1)
        out[k_.strip()] = v.strip()
    return out


def cmd_gate(args):
    """Gate table of one fish from stored inputs (nkmer/gate_run.py). Computes C11-C18; carries C01-C10 (and C19) from a
    stored ledger; a control no input reached is NOT_RUN (gate_state FAIL_MISSING), never PASS."""
    from nkmer import gate_run as GR
    binding = None
    b = (args.panel_reference_sha256, args.approved_reference_sha256, args.assembly_version)
    if any(b):
        if not all(b):
            sys.exit("reference binding needs all three: --panel-reference-sha256, --approved-reference-sha256, --assembly-version")
        binding = dict(panel_reference_sha256=b[0], approved_reference_sha256=b[1], assembly_version=b[2])
    out = args.out or os.path.join(os.getcwd(), f"gate_{args.sample}_{datetime.date.today().isoformat()}")
    not_tested = _kv(args.not_tested, "--not-tested") or {}
    allow = _kv(args.allow_not_tested, "--allow-not-tested") or {}
    if args.control_plan:
        # default controls that did not run (CONTROL_PLAN.tsv of discover / dosage): NOT_RUN can never pass, so they
        # enter as NOT_TESTED and cannot be allow-listed
        from kweave_measure import controls as CT
        plan = pd.read_csv(args.control_plan, sep="\t", comment="#", dtype=str)
        for cid, why in CT.not_tested_for_gate(plan).items():
            not_tested.setdefault(cid, f"default control NOT_RUN: {why}")
            if cid in allow:
                print(f"[gate] {cid}: allow-list ignored (default control NOT_RUN in the control plan; it can never pass)")
                allow.pop(cid)
    try:
        G, _side = GR.gate_from_stored(
            args.sample, out, targets=args.target, policy=args.policy, ledger=args.ledger, carry=args.carry,
            not_tested=not_tested or None, mapq_rows=args.mapq_rows, kmer_rows=args.kmer_rows,
            depth_rows=args.depth_rows, c12_pairs=args.c12_pair, parity=args.parity, parity_read_source=args.parity_read_source,
            spike_controls=args.spike_controls, spike_seed=args.spike_seed, panel_dir=args.panel_dir, level=args.level,
            unit_level=args.unit_level, holdout_level=args.holdout_level, holdout_fraction=args.holdout_fraction,
            holdout_reps=args.holdout_reps, holdout_seed=args.holdout_seed, lineage_level=args.lineage_level,
            filter_record=args.filter_record, word_classes=args.word_classes.split(",") if args.word_classes else None,
            allow_not_tested=allow or None, reference_binding=binding,
            bind_columns=dict(run_id=args.run_id, count_store_md5=args.count_store_md5, panel_md5=args.panel_md5,
                              panel_version=args.panel_version),
            real_fish=not args.planted, ledger_equivalence=_kv(args.ledger_equivalence, "--ledger-equivalence"))
    except (GR.GateInputError, ValueError) as e:
        sys.exit(f"gate: {e}")
    w = G.pivot(index="target", columns="control_id", values="gate_state")
    print(w.to_string())
    print(G.drop_duplicates("target")[["target", "call_gate"]].to_string(index=False))
    print(f"run_state: {G.run_state.value_counts().to_dict()}; wrote {os.path.join(out, 'gate_C01_C19.tsv')}")


def cmd_followup(args):
    """The counting pass of the default follow-up (nkmer/followup_pass.py)."""
    from nkmer import followup_pass as FP, maturity as MT
    for k_ in ("step:followup_counting_pass", "step:followup_intervals", "step:followup_chance_check", "step:followup_depth_guard"):
        MT.announce(k_)
    if not args.reference:
        args.reference = os.environ.get("NKMER_REFERENCE") or _paths().get("reference")
        if not args.reference:
            sys.exit("followup needs --reference (the FASTA of the target coordinates, with .fai)")
        print(f"[resolve] reference = {args.reference} (NKMER_REFERENCE or nkmer_paths.json)")
    if not (args.reads or args.bam or args.cram):
        sys.exit("followup needs the reads of the fish: --bam sample=file (placed records: tiling words + kept records), "
                 "--cram sample=file (with --cram-reference), or --reads sample=file (tiling words only, no junction search)")
    pol = nkmer.ReadPolicy(0, Settings().drop_flags, True, "both")
    src = {}
    for s, f in _pairs(args.bam, "--bam"):
        src[s] = nkmer.BamRecordSource(f, sample=s, drop_flags=pol.drop_flags).records
    for s, c in _cram_sources(args, pol):
        src[s] = c.records
    for s, f in _pairs(args.reads, "--reads"):
        src[s] = (lambda fs=f.split(","), s_=s: iter(nkmer.FastxSource(fs, sample=s_, policy=pol)))
    cd = None
    if args.control_depth:
        t = pd.read_csv(args.control_depth, sep="\t", comment="#")
        cd = dict(zip(t["sample"].astype(str), t.control_depth.astype(float)))
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.states)), f"followup_{datetime.date.today().isoformat()}")
    S = pd.read_csv(args.states, sep="\t", comment="#")
    if args.policy and "policy" in S.columns:
        S = S[S.policy.astype(str) == args.policy]
    f = FP.run_followup(S, args.target_intervals, args.reference, src, out, control_depth=cd, pedigree=args.pedigree,
                        pad=args.pad, step=args.step, per_tile=args.per_tile, threads=args.threads,
                        max_flagged_share=None if args.no_share_rule else FP.FU.MAX_FLAGGED_SHARE)
    print(f["summary"].to_string(index=False))
    print(f"{len(f['not_followed'])} row(s) not followed or followed in part (FOLLOWUP_not_followed.tsv gives the reason)")
    print(f"wrote {out}")


def _export_args(p):
    """Selection, gate and assembly arguments of every command that writes exports."""
    p.add_argument("--policy", help="export only this policy when a fish x feature has several rows (D1 / CR-87-5)")
    p.add_argument("--estimator", help="export only this estimator when a fish x feature has several rows")
    p.add_argument("--control-set", dest="control_set", help="export only this control set when a fish x feature has several rows")
    p.add_argument("--gate", help="gate table (.tsv, gate.gate_table rows: sample, target, control_id, gate_state, call_gate, ...)")
    p.add_argument("--gate-rule", dest="gate_rule", default="withhold_failed", choices=["withhold_failed", "flag", "withhold_not_pass"],
                   help="what a value of a failed / not-run gate becomes (default withhold_failed)")
    p.add_argument("--assembly-version", dest="assembly_version",
                   help="assembly version of the coordinates (default: nkmer_paths.json; required when --reference is not its default reference)")
    p.add_argument("--run-id", dest="run_id", help="run id compared with the gate table's run_id column (N5)")
    p.add_argument("--count-store-md5", dest="count_store_md5", help="count-store md5 compared with the gate table's count_store_md5 column")
    p.add_argument("--panel-md5", dest="panel_md5", help="panel md5 compared with the gate table's panel_md5 column")
    p.add_argument("--pedigree-fish-column", dest="pedigree_fish_column",
                   help="fish column of the pedigree when it has two accepted fish columns (e.g. fish_id and sample) that differ")
    p.add_argument("--require-bound-gate", dest="require_bound_gate", action=argparse.BooleanOptionalAction, default=True,
                   help="refuse a gate table without assembly_version / panel / run columns (default ON; --no-require-bound-gate applies "
                        "it as UNBOUND: quality PASS_UNBOUND, maturity lowered)")


def cmd_crosshap(args):
    from nkmer import crosshap as XH
    logf = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    if args.derive_from:
        ks = tuple(int(x) for x in args.k.split(",")) if args.k else XH.SETTINGS["ks"]
        bases = tuple(args.bases.split(",")) if args.bases else XH.SETTINGS["bases"]
        if args.plan:
            print(f"derive from {args.derive_from}: k {ks}, bases {bases}, no word is counted; code {XH.code_state()}; rules {XH.CONTROL_RULES}")
            return 0
        XH.derive_all(args.derive_from, args.out, ks=ks, bases=bases, log=logf, allow_dirty=args.allow_dirty, source_note=args.source_note)
        return 0
    if not args.inputs:
        raise SystemExit("crosshap: give --inputs (full run) or --derive-from (finished run)")
    ref = args.reference or os.environ.get("NKMER_REFERENCE") or _paths().get("reference")
    print(f"reference: {ref} ({'argument' if args.reference else 'NKMER_REFERENCE or nkmer_paths.json'})")
    ks = tuple(int(x) for x in args.k.split(",")) if args.k else XH.SETTINGS["ks"]
    bases = tuple(args.bases.split(",")) if args.bases else XH.SETTINGS["bases"]
    contigs = args.contigs.split(",") if args.contigs else None
    if args.plan:
        copies, segs, clusters, cat, labels, anchors, inv = XH.read_inputs(args.inputs)
        if contigs:
            copies = copies[copies.contig.isin(contigs)]
        print(f"copies {len(copies)} ({copies.haplotype.value_counts().to_dict()}), interval bp {int((copies.end - copies.start0).sum())}, "
              f"copies with CDS {segs.copy_id.nunique()}, clusters {clusters.cluster_id.nunique()}, catalogue pairs {len(cat)}, anchor pairs {len(anchors)}")
        print(f"k {ks}, bases {bases}, settings {XH.SETTINGS}")
        print(inv.to_string(index=False))
        return 0
    XH.run_all(args.inputs, ref, args.out, ks=ks, bases=bases, contigs=contigs, neg2=not args.no_neg2, bg_cache=args.bg_cache,
               allow_dirty=args.allow_dirty, log=logf)
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "measure":
        # the measurement line (kweave_measure, WL142 MS25): `nkmer_cli.py measure <command> --help`
        from kweave_measure import cli as MC
        return MC.main(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("selftest")
    for name in ("discover", "dosage"):
        p = sub.add_parser(name)
        p.add_argument("--targets", help="target definition table (.tsv)")
        p.add_argument("--targets-fasta", help="FASTA of the sequence-only targets (seq_id column)")
        p.add_argument("--reference", help="reference FASTA with .fai (path; no built-in default)")
        p.add_argument("--extra-reference", action="append", help="name=path; counted and reported, never a filter")
        p.add_argument("--exclude-fasta", action="append", help="FASTA of repeats to exclude (e.g. SINE); repeatable")
        p.add_argument("--exclude-bed", action="append", help="BED of reference intervals to exclude; repeatable")
        p.add_argument("--near-match-reference", action="store_true", help="also count one-substitution neighbours in the reference")
        p.add_argument("--k", type=int)
        p.add_argument("--cache-dir")
        p.add_argument("--out")
        p.add_argument("--haplotype", action="append", help="name=contig prefix of a combined reference; repeatable")
        p.add_argument("--background", help="own (default), all, or haplotype name(s) separated by commas")
        p.add_argument("--no-control", dest="no_control", action="append",
                       help="Cxx=reason: switch a default control off (written in every header; outputs [EXPERIMENTAL]); repeatable")
        p.add_argument("--min-control-sets", dest="min_control_sets", type=int, default=2,
                       help="independent single-copy control sets expected (column control_set; default 2)")
        p.add_argument("--array-classes", dest="array_classes",
                       help="comma list of target classes handled as arrays / high-copy targets (C20-C25 controls)")
        if name == "dosage":
            p.add_argument("--reads", action="append", help="sample=file[,file] FASTA / FASTQ (.gz ok); repeatable")
            p.add_argument("--bam", action="append", help="sample=file BAM (pure-Python reader; for a CRAM use --cram)")
            p.add_argument("--cram", action="append", help="sample=file CRAM, decoded by a native samtools (full decode; needs "
                           "--cram-reference) [EXPERIMENTAL] step:count_cram_native; repeatable")
            p.add_argument("--cram-reference", dest="cram_reference",
                           help="FASTA (with .fai) the CRAMs were aligned to; checked against the @SQ lines of each header")
            p.add_argument("--samtools", help="samtools executable (default: NKMER_SAMTOOLS, else samtools on PATH)")
            p.add_argument("--samtools-threads", dest="samtools_threads", type=int, default=2, help="samtools -@ (default 2)")
            p.add_argument("--min-base-quality", type=int, default=Settings().min_base_quality)
            p.add_argument("--drop-duplicates", action="store_true", help="drop reads flagged 0x400 (default: kept)")
            p.add_argument("--pair-policy", default=Settings().pair_policy, choices=["both", "first_only"])
            p.add_argument("--no-gc-match", action="store_true")
            p.add_argument("--ploidy-factor", type=float, default=1.0)
            p.add_argument("--no-states", action="store_true", help="0.3.0 outputs only: no result states, report or exports")
            p.add_argument("--pedigree", help="fish table (.tsv): sample / fish_id, family, CC, population (looked up, never inferred)")
            p.add_argument("--annotation", help="feature annotation (.tsv) for the exports; default: built from the target table")
            p.add_argument("--depth", help="optional table sample, target, depth_estimate (same unit as the dosage)")
            p.add_argument("--junction", help="optional table of junction rows (sample, target, junction_n_words, ...)")
            _export_args(p)
    p = sub.add_parser("states", help="result states, class notes, CC-aware report and exports from a metrics table (no reads)")
    _export_args(p)
    p.add_argument("--metrics")
    p.add_argument("--depth")
    p.add_argument("--junction")
    p.add_argument("--pedigree")
    p.add_argument("--annotation")
    p.add_argument("--reference", help="FASTA with .fai: contig order and lengths of the VCF header (optional)")
    p.add_argument("--out")
    p = sub.add_parser("maturity", help="maturity label of every step, export and command")
    p.add_argument("--out", help="write the table as TSV")
    p.add_argument("--markdown", action="store_true")
    p = sub.add_parser("export", help="GWAS / QTL exports from state rows and / or estimate rows")
    _export_args(p)
    p.add_argument("--states")
    p.add_argument("--estimates")
    p.add_argument("--annotation")
    p.add_argument("--pedigree")
    p.add_argument("--reference")
    p.add_argument("--k", type=int)
    p.add_argument("--min-fish", type=int, default=3, help="tested fish per group for a fixed difference row (default 3)")
    p.add_argument("--dosage-ranges", action="store_true", help="also list group pairs with disjoint dosage ranges (descriptive)")
    p.add_argument("--family-membership", dest="family_membership",
                   help="id-keyed family membership table (copy id -> family id); must be a row of --membership-registry")
    p.add_argument("--membership-registry-md5", dest="membership_registry_md5",
                   help="pinned md5 of the registry file (a registry rewritten after the pin is refused); recorded in the outputs")
    p.add_argument("--membership-registry", dest="membership_registry",
                   help="registry TSV (path, md5, copy_column, family_column, id_space, membership_basis, method_reference)")
    p.add_argument("--membership-min-share", dest="membership_min_share", type=float,
                   help="share of copy features the membership must cover before gene_family is [TESTED] (export default)")
    p.add_argument("--out")
    p = sub.add_parser("gate", help="gate table C01-C19 of one fish from stored counts and tables (computes C11-C18)")
    p.add_argument("--sample", required=True, help="fish id (one fish per call)")
    p.add_argument("--target", action="append", help="target (repeatable; default: the targets of the ledger / MAPQ / k-mer table)")
    p.add_argument("--policy", help="select rows of this policy in tables that have a policy column; written into the gate table")
    p.add_argument("--ledger", help="stored gate table / ledger (control_id, status, where, summary, reason, result, n_cells, cells)")
    p.add_argument("--ledger-equivalence", dest="ledger_equivalence", action="append",
                   help="run_id=<reason> | panel_md5=<reason> | count_store_md5=<reason>: declare a ledger of another run / panel equivalent")
    p.add_argument("--control-plan", dest="control_plan",
                   help="CONTROL_PLAN.tsv of discover / dosage: default controls NOT_RUN enter as NOT_TESTED (never allow-listed)")
    p.add_argument("--carry", help="controls carried from --ledger (e.g. C01-C10; default: every control the ledger holds)")
    p.add_argument("--not-tested", dest="not_tested", action="append", help="Cxx=reason: declare a control NOT_TESTED (repeatable)")
    p.add_argument("--allow-not-tested", dest="allow_not_tested", action="append",
                   help="Cxx=reason: allow-list of the author (a NOT_TESTED control then reads ALLOWED_NOT_TESTED; never a FAIL_RULE)")
    p.add_argument("--mapq-rows", dest="mapq_rows", help="C11: long table sample, target, method, estimator, control_set, "
                   "min_base_quality, duplicates, mapq_column, estimate")
    p.add_argument("--kmer-rows", dest="kmer_rows", help="C12: k-mer estimate rows (sample, target, estimator, estimate, estimand, unit, "
                   "n_units_reference, control_set)")
    p.add_argument("--depth-rows", dest="depth_rows", help="C12: depth rows (sample, target, estimator, mapq_policy, estimate, unit, n_units_reference)")
    p.add_argument("--c12-pair", dest="c12_pair", action="append", help="C12: kmer_estimator:depth_estimator:mapq_column (repeatable)")
    p.add_argument("--parity", help="C13: validation.region_parity rows (sample, read_source, row_type, name, ...)")
    p.add_argument("--parity-read-source", dest="parity_read_source", default="regions+unmapped")
    p.add_argument("--spike-controls", dest="spike_controls", help="C14: control-word counts of the fish (control_set, gc_count, count[, group])")
    p.add_argument("--spike-seed", dest="spike_seed", type=int, default=20261207)
    p.add_argument("--panel-dir", dest="panel_dir", help="C15-C17: stored catalogue folder (marker_candidates.tsv, marker_copy_incidence.tsv, targets.tsv)")
    p.add_argument("--level", help="C15-C17: level whose groups are rebuilt (e.g. family)")
    p.add_argument("--unit-level", dest="unit_level", help="C15-C17: level whose groups are the carriers (e.g. copy)")
    p.add_argument("--holdout-level", dest="holdout_level", help="C16: leave out every value of this level in turn")
    p.add_argument("--holdout-fraction", dest="holdout_fraction", type=float, help="C16: leave out a random share of the copies")
    p.add_argument("--holdout-reps", dest="holdout_reps", type=int, default=3)
    p.add_argument("--holdout-seed", dest="holdout_seed", type=int, default=20261207)
    p.add_argument("--lineage-level", dest="lineage_level", help="C17: level that holds the lineage of each copy")
    p.add_argument("--filter-record", dest="filter_record", help="C18: filter record table (gate_controls.filter_record)")
    p.add_argument("--word-classes", dest="word_classes", help="C18: word sets that must be recorded (comma list; default all)")
    p.add_argument("--panel-reference-sha256", dest="panel_reference_sha256")
    p.add_argument("--approved-reference-sha256", dest="approved_reference_sha256")
    p.add_argument("--assembly-version", dest="assembly_version")
    p.add_argument("--run-id", dest="run_id")
    p.add_argument("--count-store-md5", dest="count_store_md5")
    p.add_argument("--panel-md5", dest="panel_md5")
    p.add_argument("--panel-version", dest="panel_version")
    p.add_argument("--planted", action="store_true", help="planted / fixture data: evidence paths may name a fixture (never for a real fish)")
    p.add_argument("--out")
    p = sub.add_parser("followup", help="counting pass of the default follow-up: tiling words + kept records, then the follow-up tables")
    p.add_argument("--states", required=True, help="RESULT_STATE_per_fish_x_target.tsv of dosage / states")
    p.add_argument("--target-intervals", dest="target_intervals", required=True,
                   help="target, contig, start0, end (assembled copies / intervals of each target; 0-based, half open)")
    p.add_argument("--reference", help="FASTA (with .fai) of the target coordinates (default: NKMER_REFERENCE / nkmer_paths.json)")
    p.add_argument("--bam", action="append", help="sample=file BAM (placed records)")
    p.add_argument("--cram", action="append", help="sample=file CRAM (native samtools; needs --cram-reference)")
    p.add_argument("--cram-reference", dest="cram_reference")
    p.add_argument("--samtools")
    p.add_argument("--samtools-threads", dest="samtools_threads", type=int, default=2)
    p.add_argument("--reads", action="append", help="sample=file[,file] FASTA / FASTQ: tiling words only (no placement, no junction search)")
    p.add_argument("--control-depth", dest="control_depth", help="table sample, control_depth (default: control_depth column of --states)")
    p.add_argument("--policy", help="state rows of this policy only (when --states holds several)")
    p.add_argument("--pedigree", help="fish table for the CC-aware report (BroodLink covariates names)")
    p.add_argument("--pad", type=int, default=300_000, help="flank on each side of a target span (bp, default 300000)")
    p.add_argument("--step", type=int, default=200, help="tile length (bp, default 200)")
    p.add_argument("--per-tile", dest="per_tile", type=int, default=3, help="single-copy words per tile (default 3)")
    p.add_argument("--threads", type=int, default=2, help="threads of the reference scan (default 2)")
    p.add_argument("--no-share-rule", dest="no_share_rule", action="store_true",
                   help="follow every row in a trigger state (switch off the fewer-than-half rule)")
    p.add_argument("--out")
    p = sub.add_parser("profile")
    p.add_argument("--fasta", required=True)
    p.add_argument("--ks", default="11,15,21,25,31")
    p.add_argument("--out")
    p = sub.add_parser("spectrum")
    p.add_argument("--fasta", required=True)
    p.add_argument("--k", type=int)
    p.add_argument("--buckets", type=int, default=16)
    p.add_argument("--max-mb", type=float, default=50.0)
    p.add_argument("--out")
    p = sub.add_parser("throughput")
    p.add_argument("--mb", type=float, default=4.0)
    p.add_argument("--k", type=int)
    p.add_argument("--markers", type=int, default=200_000)
    sub.add_parser("settings")
    p = sub.add_parser("cram-plan", help="print the exact samtools command of a CRAM / BAM source (dry mode; runs nothing)")
    p.add_argument("--file", required=True)
    p.add_argument("--reference", required=True, help="the FASTA the file was aligned to (with .fai)")
    p.add_argument("--sample", default="")
    p.add_argument("--regions-bed", help="region-first mode: BED of target / control intervals (merged, padded by --pad)")
    p.add_argument("--pad", type=int, default=1000)
    p.add_argument("--unmapped", action="store_true", help="region mode: also the unplaced reads ('*')")
    p.add_argument("--drop-flags", default="0x900")
    p.add_argument("--require-flags", default="0")
    p.add_argument("--samtools-threads", type=int, default=6)
    p = sub.add_parser("control-matrix", help="the required controls of a production call (C01-C19)")
    p.add_argument("--out")
    p = sub.add_parser("rebuild", help="rebuild a panel on another assembly version and compare word states")
    p.add_argument("--targets", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--targets-fasta", help="FASTA of the sequence-only targets (seq_id column), as for dosage")
    p.add_argument("--old-reference")
    p.add_argument("--old-panel")
    p.add_argument("--mask-bed")
    p.add_argument("--haplotype", action="append")
    p.add_argument("--k", type=int)
    p.add_argument("--cache-dir")
    p.add_argument("--out")
    p = sub.add_parser("crosshap", help="cross-haplotype shared-word table: copy x copy and array x array (no reads)")
    p.add_argument("--inputs", help="folder with copies.tsv, cds_segments.tsv, clusters.tsv, catalogue_pairs.tsv, "
                   "cluster_labels.tsv, anchor_pairs.tsv, INPUTS_md5.tsv (pilot/crosshap_inputs_2026-12-17.py)")
    p.add_argument("--reference", help="indexed FASTA of both haplotypes (default: reference of nkmer_paths.json)")
    p.add_argument("--out", required=True)
    p.add_argument("--k", help="comma list (default: the settings, 17,21,31)")
    p.add_argument("--bases", help="comma list of cds, gene_span (default both)")
    p.add_argument("--contigs", help="slice for timing: copies and background restricted to these contigs (comma list)")
    p.add_argument("--no-neg2", action="store_true")
    p.add_argument("--bg-cache", help="folder for the background counts reused by the cds basis (temporary; default: none)")
    p.add_argument("--derive-from", help="folder of a finished crosshap run: copy its stored counts and compute the other columns from them (no genome scan)")
    p.add_argument("--source-note", default="", help="text about the source run for the headers (with --derive-from)")
    p.add_argument("--allow-dirty", action="store_true", help="run although the code tree has uncommitted changes (written into every header)")
    p.add_argument("--plan", action="store_true", help="print inputs, sizes and settings; compute nothing")
    args = ap.parse_args(argv)
    from nkmer import maturity as MT
    MT.announce("cli:" + (args.cmd or "selftest"))
    if args.cmd == "crosshap":
        MT.announce("step:crosshap_copy_words")
        MT.announce("step:crosshap_array_words")
        MT.announce("step:crosshap_label_seeded_membership")
        return cmd_crosshap(args)
    if args.cmd == "dosage" and not args.no_states:
        MT.announce("step:result_state_generic_catalogue_path")
    if args.cmd == "cram-plan" and args.regions_bed:
        MT.announce("step:count_region_mode")
    if args.cmd in (None, "selftest"):
        ok, _ = selftest()
        return 0 if ok else 1
    {"discover": cmd_discover, "dosage": cmd_dosage, "profile": cmd_profile, "spectrum": cmd_spectrum,
     "throughput": cmd_throughput, "settings": cmd_settings, "cram-plan": cmd_cram_plan, "control-matrix": cmd_control_matrix,
     "rebuild": cmd_rebuild, "states": cmd_states, "export": cmd_export, "maturity": cmd_maturity, "gate": cmd_gate,
     "followup": cmd_followup}[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
