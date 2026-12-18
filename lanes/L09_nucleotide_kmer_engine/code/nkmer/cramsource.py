"""CRAM / BAM record source through ONE `samtools view` pipeline (round F-C07b; the three-fish pilot's route as an
engine adapter).

Modes (the estimand differs and is carried as `read_source` into every output):
  full              every primary record of the file. Windows reads the CRAM bytes and feeds the stdin of
                    `samtools view -F <flags> -T <matching reference> -` (the pilot: /mnt/d read directly by WSL is
                    about 3.4 MB/s, the stdin feed about 200 MB/s; 17-21 min per 75 M-read fish; no file written).
  regions           records PLACED in a merged, sorted region list (`-M -L regions.bed`: each read once). Needs the
                    .crai / .bai index and random access, so samtools opens the file itself.
  regions+unmapped  the same plus the UNPLACED records only (`'*'`: unmapped pairs whose mate is also unmapped).
                    An unmapped read whose mate is mapped is placed at the mate's position: it is read only when that
                    position lies in a region (fix round F-C07c wording; review note). Reads of copies that are
                    missing from or collapsed in the reference can therefore be in neither call.
Never silently equivalent: full counts words in all primary reads; regions counts words in reads placed there.

Checks before any record is used:
  - the reference is bound to the file: @SQ names + lengths of the header must equal the .fai of `reference`
    (ReferenceMismatchError otherwise: nothing is decoded against another assembly version);
  - `expected_records` (when known): the number of records after the stream filter must equal it at the end of
    the stream (RecordCountError otherwise; raised before any count is stored);
  - flag policy: the stream filter is `-F drop_flags [-f require_flags]`, applied again in Python on every record
    (a fake stream in a test is filtered the same way).
Checkpoint = the per-fish cache store of count_reads / stream.scan_records, or a RecordStore slice (keep_slice).
Dry mode: `dry_run()` returns the exact command without running anything.

WSL: this module launches wsl.exe ONLY when `allow_wsl=True` is passed and no `stream_factory` is given. The
F-C07b coding worker did not run that path (no WSL allowed in that round): it was last run by the three-fish pilot
(lane L16, 2026-11-29) as lane glue; here it is exercised through fake streams (`stream_factory`, `header_factory`).

Native launcher (WL142, 18 Dec 2026; `launcher="native"`, the route of `nkmer_cli.py dosage --cram`): a samtools found
on this machine (find_samtools: --samtools / NKMER_SAMTOOLS / PATH) is started directly, without a shell and without
WSL: `samtools view -H -T <ref> <file>` for the header, `samtools view -@n -F <flags> [-f <flags>] -T <ref> <file>` for
the records (full SAM lines). REF_PATH / REF_CACHE point to a path that does not exist, so samtools never fetches a
reference from the network: the file is decoded against the FASTA given, or not at all. Full mode only (region mode
stays [METHOD NOT YET CORRECT] for a dosage and is planned by `cram-plan`). Maturity: step:count_cram_native.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading

from . import bamio, core
from .readers import ReadPolicy, file_fingerprint, mask_low_quality
from .stream import RecordStoreWriter, READ_SOURCES


class ReferenceMismatchError(ValueError):
    pass


class RecordCountError(RuntimeError):
    pass


class SamtoolsNotFoundError(FileNotFoundError):
    pass


NO_REMOTE_REF = os.path.join(os.path.abspath(os.sep), "nkmer_no_remote_reference_nonexistent")


def find_samtools(samtools=None):
    """argv prefix of a native samtools: `samtools` (path or name) when given, else the environment variable
    NKMER_SAMTOOLS, else 'samtools' on PATH. A path ending in .py is run with this Python (a planted stand-in of the
    tests). Raises SamtoolsNotFoundError naming the missing dependency."""
    cand = str(samtools or os.environ.get("NKMER_SAMTOOLS") or "samtools")
    if cand.lower().endswith(".py"):
        if not os.path.isfile(cand):
            raise SamtoolsNotFoundError(f"samtools stand-in {cand} does not exist {{missing runtime dependency}}")
        return [sys.executable, "-B", cand]
    hit = shutil.which(cand)
    if not hit:
        raise SamtoolsNotFoundError(
            f"samtools not found ({cand!r} is not an executable on PATH): CRAM records are decoded by samtools; install it "
            "(e.g. conda install -c bioconda samtools) and put it on PATH, or give --samtools <path> / set NKMER_SAMTOOLS "
            "{missing runtime dependency}. Other routes: convert the CRAM to BAM or FASTQ elsewhere and use --bam / --reads.")
    return [hit]


def check_reference_files(reference):
    """The reference of a CRAM: given, a file, with its .fai beside it. Raises FileNotFoundError / ValueError with the
    cause; returns the absolute path."""
    if not reference:
        raise ValueError("a CRAM is decoded only against the FASTA it was aligned to: give it (--cram-reference <fasta>)")
    ref = os.path.abspath(str(reference))
    if not os.path.isfile(ref):
        raise FileNotFoundError(f"CRAM reference {ref} does not exist")
    if not os.path.isfile(ref + ".fai"):
        raise FileNotFoundError(f"CRAM reference {ref} has no .fai index beside it (samtools faidx {os.path.basename(ref)}); "
                                "the @SQ names and lengths of the CRAM header are checked against it")
    return ref


def wsl_path(p):
    p = str(p)
    if len(p) > 1 and p[1] == ":":
        return "/mnt/" + p[0].lower() + p[2:].replace("\\", "/")
    return p.replace("\\", "/")


def header_m5(header_text):
    """{contig: M5} of the @SQ lines that carry M5 (lower case)."""
    out = {}
    for line in header_text.splitlines():
        if line.startswith("@SQ"):
            f = dict(x.split(":", 1) for x in line.split("\t")[1:] if ":" in x)
            if "SN" in f and "M5" in f:
                out[f["SN"]] = f["M5"].strip().lower()
    return out


def reference_m5(reference, names=None):
    """{contig: md5 of the upper-case sequence without white space} (SAM M5) of a FASTA, for `names` (default all)."""
    import hashlib
    out, h, name = {}, None, None
    opener = open
    with opener(str(reference), "rb") as fh:
        for line in fh:
            if line.startswith(b">"):
                if h is not None:
                    out[name] = h.hexdigest()
                name = line[1:].split()[0].decode()
                h = hashlib.md5() if (names is None or name in names) else None
            elif h is not None:
                h.update(line.strip().upper())
    if h is not None:
        out[name] = h.hexdigest()
    return out


def check_header_against_fai(header_text, reference):
    """@SQ of a SAM header against the .fai of `reference`: same names, same lengths, same order.
    Returns a dict (n_sq, has_M5, has_UR); raises ReferenceMismatchError with the first differences."""
    fai = core.read_fai(str(reference))
    if fai is None:
        raise FileNotFoundError(f"no .fai next to the reference {reference}")
    sq = bamio.sam_header_sq(header_text)
    if not sq:
        raise ReferenceMismatchError("the header holds no @SQ line: the file cannot be bound to a reference")
    ref = [(n, v[0]) for n, v in fai.items()]
    if sq != ref:
        only_h = [x for x in sq if x not in ref][:3]
        only_r = [x for x in ref if x not in sq][:3]
        why = (f"in the header only: {only_h}; in the reference only: {only_r}" if (only_h or only_r)
               else "same contigs in another order")
        raise ReferenceMismatchError(
            f"the header's @SQ ({len(sq)} contigs) are not the .fai of {reference} ({len(ref)} contigs): {why}. "
            "Decode a CRAM with the reference it was aligned to (the matching assembly version)")
    # WL142 verify fix (7): where the header carries M5 (md5 of the upper-case contig sequence, SAM spec), it is compared
    # with the reference: same names and lengths with other sequence is refused before any decode
    m5 = header_m5(header_text)
    if m5:
        got = reference_m5(reference, names=set(m5))
        bad = [(n, m5[n], got.get(n)) for n in m5 if got.get(n) != m5[n]]
        if bad:
            n, want, have = bad[0]
            raise ReferenceMismatchError(f"@SQ M5 of {len(bad)} contig(s) differ from the reference {reference} (first: {n} header M5 {want}, "
                                         f"reference {have}): same names and lengths, other sequence. Decode with the reference the file was aligned to")
    return dict(n_sq=len(sq), has_M5="\tM5:" in header_text, has_UR="\tUR:" in header_text, n_M5_checked=len(m5),
                no_ref_in_PG="no_ref" in header_text, **read_group_platform(header_text))


def read_group_platform(header_text):
    """Platform / library of the reads from the @RG lines (PL, PM, LB). The engine never assumes a platform: when
    the header has no PL tag the value is 'not in header' and the caller supplies it from the file registry
    (the cohort CRAMs are Illumina according to the registry; an earlier script's label 'MGISEQ' was wrong)."""
    pl, lb, pm = set(), set(), set()
    for l in header_text.splitlines():
        if l.startswith("@RG"):
            d = dict(x.split(":", 1) for x in l.split("\t")[1:] if ":" in x)
            pl.add(d.get("PL", ""))
            lb.add(d.get("LB", ""))
            pm.add(d.get("PM", ""))
    join = lambda s: "|".join(sorted(x for x in s if x)) or "not in header"  # noqa: E731
    return dict(platform=join(pl), platform_model=join(pm), library=join(lb), platform_source="@RG PL" if any(pl - {""}) else "not in header")


def _feed(path, stdin, limit_bytes=0):
    with open(path, "rb") as f:
        n = 0
        try:
            while True:
                b = f.read(4 << 20)
                if not b:
                    break
                stdin.write(b)
                n += len(b)
                if limit_bytes and n >= limit_bytes:
                    break
        except (BrokenPipeError, OSError):
            pass
        finally:
            try:
                stdin.close()
            except OSError:
                pass


class CramSource:
    """Records of a CRAM (or BAM) through one samtools pipeline. See the module text.

    path, reference       the file and the FASTA it was aligned to (paths; the .fai is checked against the header)
    policy                ReadPolicy used when the source is iterated directly by count_reads (flags + base quality).
                          Its drop_flags / require_flags are also the STREAM filter given to samtools. With
                          stream.scan_records several policies are applied to the same stream.
    mode                  'full' | 'regions'; include_unmapped=True with regions gives 'regions+unmapped'
    regions               [(contig, start0, end)] merged and sorted (regions.merge_regions); regions_bed = where the
                          BED is written for samtools
    expected_records      number of records after the stream filter, when known (checked at the end)
    keep_slice            path of a RecordStore to write while streaming (regions modes; manifest with regions,
                          reference, flags, record count, md5)
    stream_factory        callable -> iterable of SAM text lines (bytes); header_factory: callable -> header text.
                          Given in tests (fake streams) or by a caller with another approved route.
    allow_wsl             must be True for the built-in WSL launcher to run."""

    def __init__(self, path, reference=None, sample="", policy: ReadPolicy = None, mode="full", regions=None,
                 include_unmapped=False, expected_records=None, samtools_threads=6, wsl_distro="Ubuntu-24.04",
                 samtools="samtools", stream_factory=None, header_factory=None, allow_wsl=False, source_id=None,
                 keep_slice=None, regions_bed=None, layout="cut -f1-6,10,11", launcher="wsl"):
        self.path, self.reference, self.sample = str(path), (str(reference) if reference else None), sample
        self.policy = policy or ReadPolicy()
        if mode not in ("full", "regions"):
            raise ValueError("mode is 'full' or 'regions'")
        if launcher not in ("wsl", "native"):
            raise ValueError("launcher is 'wsl' (built-in WSL launcher, allow_wsl=True) or 'native' (samtools on this machine)")
        if launcher == "native" and mode != "full":
            raise ValueError("the native launcher counts full decodes only: region mode is [METHOD NOT YET CORRECT] for a dosage "
                             "(step:count_region_mode); plan it with `cram-plan --regions-bed`")
        self.launcher = launcher
        if mode == "full" and (regions or include_unmapped):
            raise ValueError("regions / include_unmapped belong to mode='regions'")
        if mode == "regions" and not regions:
            raise ValueError("mode='regions' needs a region list (regions.merge_regions)")
        self.mode = mode
        self.regions = [(str(c), int(s), int(e)) for c, s, e in (regions or [])]
        last = {}
        for c, s, e in self.regions:
            if e <= s or s < last.get(c, 0):
                raise ValueError("regions must be non-empty, merged and sorted inside each contig (use regions.merge_regions)")
            last[c] = e
        self.include_unmapped = bool(include_unmapped)
        self.read_source = "full" if mode == "full" else ("regions+unmapped" if include_unmapped else "regions")
        assert self.read_source in READ_SOURCES
        self.regions_hash = core.sha256_bytes(*[f"{c}:{s}-{e}" for c, s, e in self.regions])[:16] if self.regions else ""
        self.regions_bp = sum(e - s for _c, s, e in self.regions)
        self.expected_records = expected_records
        self.samtools_threads, self.wsl_distro, self.samtools = int(samtools_threads), wsl_distro, samtools
        self.stream_factory, self.header_factory, self.allow_wsl = stream_factory, header_factory, allow_wsl
        self.keep_slice, self.regions_bed, self.layout = keep_slice, regions_bed, layout
        self.stream_drop_flags, self.stream_require_flags = self.policy.drop_flags, self.policy.require_flags
        fp = file_fingerprint(self.path) if os.path.exists(self.path) else os.path.basename(self.path)
        self.source_id = source_id or (
            f"cram|{sample}|{fp}|samtools view -F 0x{self.stream_drop_flags:x}"
            + (f" -f 0x{self.stream_require_flags:x}" if self.stream_require_flags else "")
            + f"|{self.read_source}" + (f"|regions:{self.regions_hash}" if self.regions else ""))
        self.header_check = None
        self.reset_counters()

    def reset_counters(self):
        self.n_records = self.n_duplicates = self.n_unmapped = self.n_qcfail = self.n_no_seq = self.n_bases = 0
        self.n_filtered_in_python = 0

    # ------------------------------------------------------------------ the command
    def _view(self):
        f = f"-F 0x{self.stream_drop_flags:x}" + (f" -f 0x{self.stream_require_flags:x}" if self.stream_require_flags else "")
        ref = f" -T '{wsl_path(self.reference)}'" if self.reference else ""
        return f"{self.samtools} view -@{self.samtools_threads} {f}{ref}"

    def bed_path(self):
        return self.regions_bed or (self.keep_slice + ".regions.bed" if self.keep_slice else None)

    def native_argv(self, header=False):
        """argv of the native launcher (no shell): header or record stream of a full decode."""
        base = find_samtools(self.samtools if self.samtools != "samtools" else None)
        ref = check_reference_files(self.reference)
        if header:
            return base + ["view", "-H", "-T", ref, self.path]
        f = ["-F", f"0x{self.stream_drop_flags:x}"] + (["-f", f"0x{self.stream_require_flags:x}"] if self.stream_require_flags else [])
        return base + ["view", f"-@{self.samtools_threads}"] + f + ["-T", ref, self.path]

    def preflight(self):
        """Checks of the native route before any record is read: CRAM file, reference + .fai, samtools. Returns the argv."""
        if not os.path.isfile(self.path):
            raise FileNotFoundError(f"CRAM {self.path} does not exist")
        return self.native_argv()

    @staticmethod
    def _native_env():
        return dict(os.environ, REF_PATH=NO_REMOTE_REF, REF_CACHE=NO_REMOTE_REF)

    def _native_header(self):
        p = subprocess.run(self.native_argv(header=True), capture_output=True, env=self._native_env())
        if p.returncode != 0:
            raise RuntimeError(f"samtools view -H ended with exit code {p.returncode}: {p.stderr[-500:]!r}")
        return p.stdout.decode("utf-8", "replace")

    def _native_stream(self):
        p = subprocess.Popen(self.native_argv(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=self._native_env(),
                             bufsize=1 << 24)
        err = []
        th = threading.Thread(target=lambda: err.append(p.stderr.read()), daemon=True)
        th.start()
        try:
            for line in p.stdout:
                yield line
        finally:
            p.stdout.close()
            rc = p.wait()
            th.join(5)
        if rc != 0:
            raise RuntimeError(f"samtools view ended with exit code {rc}: {b''.join(err)[-500:]!r}")

    def command(self):
        """The exact bash command of the pipeline (text). Full mode reads the CRAM from stdin."""
        if self.launcher == "native":
            try:
                return " ".join(self.native_argv())
            except (FileNotFoundError, ValueError) as e:
                return f"<native samtools route not ready: {e}>"
        env ="export REF_PATH=/nonexistent REF_CACHE=/nonexistent; set -o pipefail; "
        if self.mode == "full":
            return env + f"{self._view()} - | {self.layout}"
        bed = self.bed_path() or "<regions.bed: give regions_bed= or keep_slice=>"
        one = f"{self._view()} -M -L '{wsl_path(bed)}' '{wsl_path(self.path)}'"
        if self.include_unmapped:
            return env + "{ " + one + f"; {self._view()} '{wsl_path(self.path)}' '*'; }} | {self.layout}"
        return env + f"{one} | {self.layout}"

    def write_bed(self):
        bed = self.bed_path()
        if bed is None:
            raise ValueError("mode='regions' needs regions_bed= (or keep_slice=) to write the region list for samtools")
        os.makedirs(os.path.dirname(os.path.abspath(bed)) or ".", exist_ok=True)
        with open(bed, "w", newline="\n") as fh:
            for c, s, e in self.regions:
                fh.write(f"{c}\t{s}\t{e}\n")
        return bed

    def dry_run(self, write_bed=False):
        """What would run, without running it: dict(launcher, command, stdin, read_source, ...)."""
        d = dict(launcher=(f"wsl.exe -d {self.wsl_distro} -e bash -c <command>" if self.launcher == "wsl"
                           else "native samtools (no shell, no WSL; REF_PATH / REF_CACHE switched off)"), command=self.command(),
                 stdin=("none (samtools opens the file)" if self.launcher == "native"
                        else "CRAM bytes written by Windows Python in 4-MB blocks" if self.mode == "full"
                        else "none (samtools opens the file and its index for random access)"),
                 read_source=self.read_source, file=self.path, reference=self.reference,
                 stream_filter=f"-F 0x{self.stream_drop_flags:x}" + (f" -f 0x{self.stream_require_flags:x}" if self.stream_require_flags else ""),
                 n_regions=len(self.regions), regions_bp=self.regions_bp, regions_hash=self.regions_hash,
                 regions_bed=self.bed_path(), expected_records=self.expected_records, source_id=self.source_id,
                 index_needed=self.mode == "regions",
                 index_present=(os.path.exists(self.path + ".crai") or os.path.exists(self.path + ".bai")
                                or os.path.exists(os.path.splitext(self.path)[0] + ".bai")))
        if write_bed and self.mode == "regions":
            d["regions_bed"] = self.write_bed()
        return d

    # ------------------------------------------------------------------ the built-in launcher (not run by tests)
    def _wsl(self, cmd):
        if not self.allow_wsl:
            raise PermissionError("the built-in launcher runs samtools under WSL: pass allow_wsl=True (author's go: "
                                  "bounded CRAM streaming) or give stream_factory / header_factory")
        return ["wsl.exe", "-d", self.wsl_distro, "-e", "bash", "-c", cmd]

    def _default_header(self):  # pragma: no cover - needs WSL
        self._wsl("")
        if self.mode == "full":
            p = subprocess.Popen(self._wsl(f"{self.samtools} view -H -"), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL)
            threading.Thread(target=_feed, args=(self.path, p.stdin, 64 << 20), daemon=True).start()
        else:
            p = subprocess.Popen(self._wsl(f"{self.samtools} view -H '{wsl_path(self.path)}'"), stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL)
        text = p.stdout.read().decode("utf-8", "replace")
        p.wait()
        return text

    def _default_stream(self):  # pragma: no cover - needs WSL
        self._wsl("")
        if self.mode == "regions":
            self.write_bed()
            if not self.dry_run()["index_present"]:
                raise FileNotFoundError(f"{self.path}: no .crai / .bai index; region mode needs one (not created here)")
        p = subprocess.Popen(self._wsl(self.command()), stdin=subprocess.PIPE if self.mode == "full" else None,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=1 << 24)
        if self.mode == "full":
            threading.Thread(target=_feed, args=(self.path, p.stdin), daemon=True).start()
        err = []
        threading.Thread(target=lambda: err.append(p.stderr.read()), daemon=True).start()
        for line in p.stdout:
            yield line
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"samtools pipeline ended with exit code {rc}: {b''.join(err)[-500:]!r}")

    # ------------------------------------------------------------------ records
    def records(self):
        """Records after the stream filter (drop_flags / require_flags); duplicate, pair and base-quality policies
        are applied by the consumer. Header check first; record count check last."""
        if self.reference is None:
            raise NotImplementedError(
                "CRAM is decoded only against its own reference: give reference= (the FASTA the file was aligned "
                "to). Approved routes: (1) Galaxy: samtools fastq / view -b to FASTQ or BAM, then FastxSource / "
                "BamSource; (2) samtools under WSL with the author's go (this class, allow_wsl=True); (3) any "
                "caller-supplied stream (stream_factory).")
        native = self.launcher == "native"
        header = (self.header_factory or (self._native_header if native else self._default_header))()
        self.header_check = check_header_against_fai(header, self.reference)
        self.reset_counters()
        writer = None
        if self.keep_slice:
            if self.mode == "full":
                raise ValueError("keep_slice is for the region modes (a full decode is not kept as a file)")
            writer = RecordStoreWriter(self.keep_slice, dict(
                kind="slice", origin_source_id=self.source_id, read_source=self.read_source, file=self.path,
                reference=self.reference, drop_flags=self.stream_drop_flags, require_flags=self.stream_require_flags,
                regions=self.regions, regions_hash=self.regions_hash, regions_bp=self.regions_bp,
                include_unmapped=self.include_unmapped, command=self.command(), header_check=self.header_check))
        drop, req = self.stream_drop_flags, self.stream_require_flags
        for rec in bamio.read_sam_text((self.stream_factory or (self._native_stream if native else self._default_stream))()):
            fl = rec[0]
            if fl & drop or (req and (fl & req) != req):
                self.n_filtered_in_python += 1
                continue
            self.n_records += 1
            if fl & 0x400:
                self.n_duplicates += 1
            if fl & 0x4:
                self.n_unmapped += 1
            if fl & 0x200:
                self.n_qcfail += 1
            if not rec[5]:
                self.n_no_seq += 1
            self.n_bases += len(rec[5])
            if writer is not None:
                writer.add(rec)
            yield rec
        if self.expected_records is not None and self.n_records != int(self.expected_records):
            raise RecordCountError(f"{self.path}: {self.n_records:,} records after the stream filter, expected "
                                   f"{int(self.expected_records):,}; the stream is incomplete or is another file: "
                                   "nothing is stored")
        if writer is not None:
            self.slice_manifest = writer.close(stream_records=self.n_records)

    def stats(self):
        return dict(records=self.n_records, duplicates=self.n_duplicates, unmapped=self.n_unmapped,
                    qcfail=self.n_qcfail, no_sequence=self.n_no_seq, bases=self.n_bases,
                    filtered_in_python=self.n_filtered_in_python, read_source=self.read_source)

    # ------------------------------------------------------------------ direct use by count_reads (one policy)
    def __iter__(self):
        pol = self.policy

        def kept():
            for r in self.records():
                if r[5] and not pol.skip(r[0]):
                    yield r[5], r[6]
        if pol.min_base_quality > 0:
            yield from mask_low_quality(kept(), pol.min_base_quality, 33)
        else:
            for seq, _q in kept():
                yield seq

    def __call__(self):
        return iter(self)
