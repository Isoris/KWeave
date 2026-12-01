"""One pass over a record stream for several consumers (round F-C07b).

scan_records()   ONE pass over positional records (bamio.Rec) feeds, at once: k-mer counting under several read
                 policies (each policy = its own cache store, exactly as count_reads: source + policy + k, batches
                 tagged with the panel version) and any number of observers (the depth accumulator, a bait
                 extractor, a spanning-read counter). The stream is opened only when something is missing: a
                 complete store answers without a recount; another policy or panel version is never answered
                 from a store of a different one. Records are partitioned by flag signature, so a read is turned
                 into k-mers once per base-quality threshold whatever the number of flag policies
                 (duplicates in = non-duplicate + duplicates-only is then exact by construction and tested).
BaitSet          the union of the words of all panels and control sets, both orientations in one hashed table.
bait_extract     observer: keeps every record that holds at least one bait word (qualities ignored: a superset
                 of what any base-quality policy can count) in a RecordStore.
RecordStore      compact per-fish store of records (gzip text, 8-field SAM lines: QNAME FLAG RNAME POS MAPQ CIGAR
                 SEQ QUAL) + manifest.json (what was read: source, read_source, flags, regions, bait hash,
                 records in / kept, md5). Used for region slices and for bait extracts.
StoreSource      a RecordStore as a record source. A bait store answers a panel ONLY when every word of the panel
                 is in the bait set (BaitContainmentError names how many are outside); a store never answers a
                 policy that keeps flags the store dropped.
read_source      every source carries read_source = full | regions | regions+unmapped (the estimand differs:
                 words in all primary reads, or words in reads PLACED in the regions; '+unmapped' adds the UNPLACED
                 records only (samtools '*'): an unmapped read whose mate is mapped is placed at the mate's position
                 and is read only when that position lies in a region). It is written into the cache report note and
                 the store manifest and must be carried into every output row. Fix round F-C07c: it is part of the
                 count-store identity (store_ident) and an unlabelled source is 'not declared' (refused with a cache).
                 Every counting path checks bait containment (check_bait_containment) and the reference binding.
"""
from __future__ import annotations

import datetime
import gzip
import hashlib
import json
import os

import numpy as np

from . import bamio, core
from .cache import CountStore, CacheReport
from .readers import ReadPolicy, mask_low_quality
from .settings import Settings

STORE_SCHEMA = "nkmer-recordstore-1"
READ_SOURCES = ("full", "regions", "regions+unmapped")


class BaitContainmentError(ValueError):
    pass


class StorePolicyError(ValueError):
    pass


# ------------------------------------------------------------------------------------------------ helpers

def batches(records, n):
    buf = []
    for r in records:
        buf.append(r)
        if len(buf) >= n:
            yield buf
            buf = []
    if buf:
        yield buf


def join_masked(recs, min_q):
    """Reads of a batch joined by 'N' with bases below min_q turned into 'N' (the engine's one masking routine,
    readers.mask_low_quality; a read without stored qualities stays unmasked)."""
    if not recs:
        return b""
    if min_q <= 0:
        return b"N".join(r[5] for r in recs)
    off = recs[0].qual_offset
    return next(mask_low_quality(((r[5], r[6]) for r in recs), min_q, off, batch_reads=10 ** 12)).data


def _open_records(source):
    """A source -> iterator of bamio.Rec. Accepts an object with .records(), a callable, or an iterable."""
    if hasattr(source, "records"):
        return iter(source.records())
    return iter(source() if callable(source) else source)


# ------------------------------------------------------------------------------------------------ one pass

def resolve_read_source(source, read_source=None, cache=False):
    """The read_source of a stream: the explicit argument, else the source's attribute. Fix round F-C07c (review D3):
    an unlabelled source is NEVER called 'full'; it is 'not declared', and a cache (which would mix modes) refuses it."""
    rs = read_source or getattr(source, "read_source", None)
    if rs is not None and rs not in READ_SOURCES:
        raise ValueError(f"read_source '{rs}' is not one of {READ_SOURCES}")
    if rs is None and cache:
        raise ValueError("the read source does not declare read_source (full | regions | regions+unmapped): a cache "
                         "store cannot be read or written for it (one store must never answer two modes); pass "
                         "read_source= or use a source object that carries it")
    return rs or "not declared"


def store_ident(source_id, policy_key, read_source):
    """Count-store identity. 'full' keeps the historical identity (source + policy) so the stores counted before this
    round stay usable; any other mode carries its read_source (and the source id carries the regions hash) in the
    identity itself, so a region store never answers a full-decode request with the same explicit source_id."""
    if read_source == "full":
        return f"{source_id}||policy:{policy_key}"
    return f"{source_id}||read_source:{read_source}||policy:{policy_key}"


def check_bait_containment(source, kmers, k, bait=None, source_id=None):
    """Called by every counting path (review D4). A bait record store answers only a panel inside its bait set; a
    source id that names a bait store but comes with a stream that cannot prove containment is refused."""
    if hasattr(source, "check_panel") and getattr(source, "kind", "") == "bait":
        source.check_panel(kmers, k, bait=bait if bait is not None else getattr(source, "bait", None))
        return True
    if str(source_id or "").startswith("recordstore|bait|"):
        raise BaitContainmentError(f"source id {str(source_id)[:60]}... names a bait record store, but the stream given is not "
                                   "that StoreSource: containment of the panel in the bait set cannot be checked; count "
                                   "through StoreSource(path) (with its BaitSet) instead")
    return False


def check_reference_binding(panel_reference_sha256=None, approved_reference_sha256=None, what="counting"):
    """Refuse when a panel built on one reference is used against another (review fix 5). Returns the binding text."""
    if panel_reference_sha256 and approved_reference_sha256:
        if panel_reference_sha256.lower() != approved_reference_sha256.lower():
            from .panel import PanelReferenceError
            raise PanelReferenceError(f"{what}: the panel was built on reference {panel_reference_sha256[:16]}..., the "
                                      f"approved reference is {approved_reference_sha256[:16]}...: refused (rebuild the "
                                      "panel on the approved assembly)")
        return "bound"
    return "NOT_BOUND"


def scan_records(source, k=None, kmers=None, policies=(), cache_dir=None, source_id=None, panel_version="",
                 compatible_panel_versions=(), observers=(), settings: Settings = None, batch_reads=5000, log=None,
                 target_set_hash="", threads=None, read_source=None, bait=None, panel_reference_sha256=None,
                 approved_reference_sha256=None):
    """One pass over `source` (records) for several read policies and observers.

    kmers      uint64 array (canonical), counted under every policy of `policies`; None = observers only.
    policies   iterable of ReadPolicy. Each gets its own store (identity: source_id + read_source + policy.key() + k;
               see store_ident).
    observers  objects with .wants() -> bool (False = already complete, e.g. answered from its own store),
               .add(list of Rec) and .finish(stats dict). They see every record the source yields.
    read_source  explicit label, else the source's attribute; unlabelled = 'not declared' (refused with a cache).
    bait       the BaitSet of a bait StoreSource (containment is checked automatically for every bait store).
    panel_reference_sha256 / approved_reference_sha256  refused when they differ.
    Returns dict(counts={policy: int64 array aligned to `kmers`}, reports={policy: CacheReport},
                 stream_opened=bool, stats=dict, read_source=str, reference_binding=str)."""
    S = settings or Settings()
    threads = threads or S.threads or 1
    policies = list(policies)
    source_id = source_id or getattr(source, "source_id", None)
    binding = check_reference_binding(panel_reference_sha256, approved_reference_sha256, "scan_records")
    if kmers is not None and policies:
        check_bait_containment(source, kmers, k, bait, source_id)
    read_source = resolve_read_source(source, read_source, cache=cache_dir is not None and kmers is not None and bool(policies))
    src_drop = getattr(source, "stream_drop_flags", 0)
    src_req = getattr(source, "stream_require_flags", 0)
    for p in policies:
        if src_drop & ~p.drop_flags:
            # the stream dropped records this policy would keep
            dup_only = (src_drop & ~p.drop_flags) == 0x400 and not p.keep_duplicates
            if not dup_only:
                raise StorePolicyError(f"the source dropped flags 0x{src_drop:x}; policy {p.key()} keeps some of them: "
                                       "it cannot be answered from this stream")
        if src_req and (p.require_flags & src_req) != src_req:
            raise StorePolicyError(f"the source holds only records with flags 0x{src_req:x}; policy {p.key()} is wider")
    out = dict(counts={}, reports={}, stream_opened=False, stats={}, read_source=read_source, reference_binding=binding)
    stores, missing, req = {}, {}, None
    if kmers is not None and policies:
        core.check_k(k)
        req = np.asarray(kmers, core.U64)
        ks = np.unique(req)
        versions = {panel_version, *compatible_panel_versions}
        for p in policies:
            if cache_dir is None:
                stores[p], missing[p] = None, ks
                continue
            if not source_id:
                raise ValueError("scan_records with a cache needs source_id (which read set is this?)")
            ident = store_ident(source_id, p.key(), read_source)
            st = CountStore(cache_dir, "reads", core.sha256_bytes(ident), k, ident)
            c, _used = st.lookup(ks, panel_versions=versions)
            stores[p], missing[p] = st, ks[c < 0]
    need_kmers = [p for p in policies if kmers is not None and missing[p].size]
    live = [o for o in observers if o.wants()]
    stats = dict(n_records=0, n_bases=0)
    per_policy = {p: dict(n_reads=0, n_bases=0) for p in need_kmers}
    counted = {}
    if need_kmers or live:
        out["stream_opened"] = True
        union = np.unique(np.concatenate([missing[p] for p in need_kmers])) if need_kmers else np.zeros(0, core.U64)
        index = core.KmerIndex(union) if need_kmers else None
        cnt = {p: np.zeros(union.size, np.int64) for p in need_kmers}
        qs = sorted({p.min_base_quality for p in need_kmers})
        by_q = {q: [p for p in need_kmers if p.min_base_quality == q] for q in qs}
        sig_cache = {}

        def work(args):
            q, groups = args
            res = []
            for sig, recs in groups:
                data = join_masked(recs, q)
                _pos, ci = core._chunk_hits(core.encode(data), k, index)
                if ci.size:
                    u, c = np.unique(ci, return_counts=True)
                    res.append((sig, u, c))
            return q, res

        for recs in batches(_open_records(source), batch_reads):
            stats["n_records"] += len(recs)
            stats["n_bases"] += sum(len(r[5]) for r in recs)
            for o in live:
                o.add(recs)
            if not need_kmers:
                continue
            tasks = []
            by_flag = {}                      # one pass over the records: a batch holds a handful of distinct flag values
            for r in recs:
                if r[5]:
                    by_flag.setdefault(r[0], []).append(r)
            nb_flag = {fl: sum(map(len, (r[5] for r in rr))) for fl, rr in by_flag.items()}
            for q in qs:
                pol = by_q[q]
                groups, nb_sig = {}, {}
                for fl, rr in by_flag.items():
                    sig = sig_cache.get((q, fl))
                    if sig is None:
                        sig = sig_cache[(q, fl)] = tuple(not p.skip(fl) for p in pol)
                    if any(sig):
                        groups.setdefault(sig, []).extend(rr)
                        nb_sig[sig] = nb_sig.get(sig, 0) + nb_flag[fl]
                for sig, rr in groups.items():
                    for keep, p in zip(sig, pol):
                        if keep:
                            per_policy[p]["n_reads"] += len(rr)
                            per_policy[p]["n_bases"] += nb_sig[sig]
                tasks.append((q, list(groups.items())))
            for q, res in core._map(work, tasks, threads):
                pol = by_q[q]
                for sig, u, c in res:
                    for keep, p in zip(sig, pol):
                        if keep:
                            cnt[p][u] += c
        for o in live:
            o.finish(dict(stats, source_id=source_id, read_source=read_source))
        for p in need_kmers:
            counted[p] = cnt[p][np.searchsorted(union, missing[p])]
    out["stats"] = stats
    if kmers is not None:
        ks = np.unique(req)
        versions = {panel_version, *compatible_panel_versions}
        for p in policies:
            st, miss = stores[p], missing[p]
            note = "read stream not opened"
            written, used = "", []
            if miss.size:
                pp = per_policy[p]
                note = f"{pp['n_reads']:,} reads, {pp['n_bases']:,} bases read for the missing markers"
            if st is None:
                c = counted[p]
                counts = c[np.searchsorted(miss, ks)]
            else:
                if miss.size:
                    written = st.add_batch(miss, counted[p], target_set_hash, None, None,
                                           dict(n_reads=per_policy[p]["n_reads"], n_bases=per_policy[p]["n_bases"]),
                                           panel_version=panel_version)
                counts, used = st.lookup(ks, panel_versions=versions)
            rep = CacheReport("reads", store_ident(source_id, p.key(), read_source), k, int(ks.size), int(ks.size - miss.size),
                              int(miss.size), used, written, st.dir if st else "",
                              note + f"; policy {p.key()}; panel version '{panel_version}'; read_source {read_source}")
            if log:
                log(rep.line())
            out["counts"][p] = counts[np.searchsorted(ks, req)]
            out["reports"][p] = rep
    return out


# ------------------------------------------------------------------------------------------------ record store

class RecordStoreWriter:
    """Writes records (or raw 8-field SAM lines) to <path> (gzip text) and, on close, <path>.manifest.json."""

    def __init__(self, path, manifest: dict, compresslevel=1):
        self.path = str(path)
        os.makedirs(os.path.dirname(os.path.abspath(self.path)) or ".", exist_ok=True)
        self._tmp = self.path + ".part"
        self._fh = gzip.open(self._tmp, "wb", compresslevel=compresslevel)
        self.manifest = dict(schema=STORE_SCHEMA, **manifest)
        self.n = 0
        self.n_bases = 0

    def add(self, rec):
        self._fh.write(bamio.format_sam_line(rec, 8))
        self.n += 1
        self.n_bases += len(rec[5])

    def close(self, **extra):
        self._fh.close()
        os.replace(self._tmp, self.path)
        h = hashlib.md5()
        with open(self.path, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 22), b""):
                h.update(b)
        self.manifest.update(records_kept=self.n, bases_kept=self.n_bases, md5=h.hexdigest(),
                             bytes=os.path.getsize(self.path), complete=True,
                             written=datetime.datetime.now().isoformat(timespec="seconds"), **extra)
        tmp = self.path + ".manifest.json.tmp"
        with open(tmp, "w") as fh:
            json.dump(self.manifest, fh, indent=1)
        os.replace(tmp, self.path + ".manifest.json")
        return self.manifest


def store_manifest(path):
    """Manifest of a complete record store, or None (absent or incomplete = not usable as a checkpoint)."""
    m = str(path) + ".manifest.json"
    if not (os.path.exists(m) and os.path.exists(str(path))):
        return None
    with open(m) as fh:
        man = json.load(fh)
    return man if man.get("schema") == STORE_SCHEMA and man.get("complete") else None


class StoreSource:
    """A RecordStore as a source of records.

    panel_kmers  when the store is a bait extract, the words about to be counted: every one must be in the bait set
                 (`bait` = the BaitSet, or the hash is compared when the panel IS the bait set). Otherwise
                 BaitContainmentError: reads holding only the outside words were never kept, their counts would
                 be too low.
    verify_md5   re-hash the file before use (default True)."""

    def __init__(self, path, verify_md5=True, bait=None):
        self.path, self.bait = str(path), bait
        man = store_manifest(self.path)
        if man is None:
            raise FileNotFoundError(f"{self.path}: no complete record store (file + manifest with complete = true)")
        if verify_md5:
            h = hashlib.md5()
            with open(self.path, "rb") as fh:
                for b in iter(lambda: fh.read(1 << 22), b""):
                    h.update(b)
            if h.hexdigest() != man["md5"]:
                raise StorePolicyError(f"{self.path}: md5 differs from its manifest; the store is not used")
        self.manifest = man
        self.read_source = man.get("read_source") or None      # unlabelled store = not declared, never 'full'
        self.stream_drop_flags = int(man.get("drop_flags", 0))
        self.stream_require_flags = int(man.get("require_flags", 0))
        self.kind = man.get("kind", "slice")
        self.source_id = (f"recordstore|{self.kind}|{man.get('origin_source_id', '')}|md5:{man['md5']}"
                          f"|{self.read_source or 'not declared'}")
        self.n_records = 0

    def check_panel(self, kmers, k, bait=None):
        """Refuse a panel that the bait store cannot answer. Returns the number of words checked."""
        if self.kind != "bait":
            return 0
        kmers = np.unique(np.asarray(kmers, core.U64))
        if int(self.manifest.get("k", -1)) != int(k):
            raise BaitContainmentError(f"bait store built at k = {self.manifest.get('k')}, panel at k = {k}")
        if core.kmer_set_hash(kmers, k) == self.manifest.get("bait_hash"):
            return int(kmers.size)
        if bait is None:
            raise BaitContainmentError("the panel is not the bait set of this store; give the BaitSet so that "
                                       "containment can be checked word by word")
        if bait.hash != self.manifest.get("bait_hash"):
            raise BaitContainmentError("the BaitSet given is not the one this store was extracted with")
        inside = bait.contains(kmers)
        if not inside.all():
            outside = core.decode_kmers(kmers[~inside][:5], k).tolist()
            raise BaitContainmentError(f"{int((~inside).sum()):,} of {kmers.size:,} panel words are outside the bait "
                                       f"set of this store (first: {outside}); extract again with a bait set "
                                       "that holds them, or count on the original stream")
        return int(kmers.size)

    def records(self):
        self.n_records = 0
        with gzip.open(self.path, "rb") as fh:
            for rec in bamio.read_sam_text(fh):
                self.n_records += 1
                yield rec
        if self.n_records != self.manifest["records_kept"]:
            raise StorePolicyError(f"{self.path}: {self.n_records:,} records read, manifest says "
                                   f"{self.manifest['records_kept']:,}")

    def __call__(self):
        return self.records()


# ------------------------------------------------------------------------------------------------ bait extraction

class BaitSet:
    """Union of word sets (canonical uint64) at one k. The membership table holds both orientations, so a read is
    tested with forward-strand k-mers only (half the passes of canonical counting)."""

    def __init__(self, kmer_sets, k):
        core.check_k(k)
        if not isinstance(kmer_sets, dict):
            kmer_sets = {"": kmer_sets}
        self.k = int(k)
        self.sets = {n: int(np.unique(np.asarray(v, core.U64)).size) for n, v in kmer_sets.items()}
        self.kmers = np.unique(np.concatenate([np.asarray(v, core.U64) for v in kmer_sets.values()]))
        if self.kmers.size and not (core.canonical_int(self.kmers, k) == self.kmers).all():
            raise ValueError("bait words must be canonical k-mers")
        self.hash = core.kmer_set_hash(self.kmers, k)
        self._index = core.KmerIndex(np.concatenate([self.kmers, core.revcomp_int(self.kmers, k)]))

    def __len__(self):
        return int(self.kmers.size)

    def contains(self, kmers):
        kmers = np.asarray(kmers, core.U64)
        if not self.kmers.size:
            return np.zeros(kmers.size, bool)
        i = np.minimum(np.searchsorted(self.kmers, kmers), self.kmers.size - 1)
        return self.kmers[i] == kmers

    def hit_mask(self, seqs):
        """bool per sequence: holds at least one bait word (either strand)."""
        n = len(seqs)
        out = np.zeros(n, bool)
        if not n or not self.kmers.size:
            return out
        lens = np.fromiter((len(s) for s in seqs), np.int64, n)
        starts = np.concatenate([[0], np.cumsum(lens + 1)[:-1]])
        km, ok = core.forward_kmers(core.encode(b"N".join(seqs)), self.k)
        pos, _ci = self._index.lookup(km)
        if pos.size:
            pos = pos[ok[pos]]
            out[np.unique(np.searchsorted(starts, pos, side="right") - 1)] = True
        return out


class BaitExtractor:
    """Observer of scan_records: writes the records that hold a bait word to a RecordStore.
    A complete store with the same identity (origin source, bait hash, flags, read_source) makes wants() False."""

    def __init__(self, bait: BaitSet, path, origin_source_id, read_source="full", drop_flags=0x900, require_flags=0,
                 reference="", regions_hash="", extra=None):
        if read_source not in READ_SOURCES:
            raise ValueError(f"read_source must be one of {READ_SOURCES}")
        self.bait, self.path = bait, str(path)
        self.identity = dict(kind="bait", origin_source_id=origin_source_id, read_source=read_source, k=bait.k,
                             bait_hash=bait.hash, n_bait_words=len(bait), bait_sets=bait.sets,
                             drop_flags=int(drop_flags), require_flags=int(require_flags), reference=str(reference),
                             regions_hash=regions_hash, **(extra or {}))
        self._w = None
        self.records_in = self.bases_in = 0
        man = store_manifest(self.path)
        self.complete = bool(man) and all(man.get(a) == b for a, b in self.identity.items())
        if man and not self.complete:
            raise StorePolicyError(f"{self.path} exists with another identity (bait set, source, flags or read "
                                   "source); it is not overwritten: choose another path or delete it")
        self.manifest = man

    def wants(self):
        return not self.complete

    def add(self, recs):
        if self._w is None:
            self._w = RecordStoreWriter(self.path, self.identity)
        recs = [r for r in recs if r[5]]
        self.records_in += len(recs)
        self.bases_in += sum(len(r[5]) for r in recs)
        for i in np.flatnonzero(self.bait.hit_mask([r[5] for r in recs])):
            self._w.add(recs[i])

    def finish(self, stats):
        if self._w is None:
            self._w = RecordStoreWriter(self.path, self.identity)
        self.manifest = self._w.close(records_in=self.records_in, bases_in=self.bases_in,
                                      stream_records=stats.get("n_records"))
        self.complete = True


def bait_extract(source, bait: BaitSet, path, log=None, batch_reads=5000, reference=""):
    """One pass: keep the records of `source` that hold a bait word. Returns the store manifest; a complete store
    with the same identity is returned without opening the stream."""
    ex = BaitExtractor(bait, path, getattr(source, "source_id", ""), getattr(source, "read_source", None) or "not declared",
                       getattr(source, "stream_drop_flags", 0), getattr(source, "stream_require_flags", 0),
                       reference or getattr(source, "reference", "") or "", getattr(source, "regions_hash", ""))
    res = scan_records(source, observers=[ex], batch_reads=batch_reads, log=log)
    if log:
        m = ex.manifest
        log(f"[bait] {path}: stream opened {res['stream_opened']}; records in {m.get('records_in')}, kept {m['records_kept']}")
    return ex.manifest


class ListSource:
    """Records held in memory (tests, small slices) as a source with the attributes scan_records reads."""

    def __init__(self, recs, source_id, read_source="full", drop_flags=0, require_flags=0):
        self._recs, self.source_id, self.read_source = recs, source_id, read_source
        self.stream_drop_flags, self.stream_require_flags = drop_flags, require_flags
        self.opened = 0

    def records(self):
        self.opened += 1
        return iter(self._recs)
