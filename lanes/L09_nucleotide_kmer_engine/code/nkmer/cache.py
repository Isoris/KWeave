"""Reusable on-disk count cache.

One store = one counted source (a reference FASTA, or one read set) at one k:
    <cache_dir>/<kind>/<source_hash[:24]>_k<k>/manifest.json + batch_0001.npz, batch_0002.npz, ...
Each batch holds the k-mers that were missing from the store when a target set asked for them, with the hash of
that target set. So the key is (source hash, k, target-set hash): a second request for the same target set is
answered from the store and counts nothing; a new target set counts only the k-mers no earlier batch holds.
Rules: (1) nothing is recomputed silently: every request returns a CacheReport that says how many k-mers came
from the store and how many were counted; (2) a batch file whose sha256 differs from the manifest raises
CacheIntegrityError (no silent recount); (3) a read store refuses a second batch when the read stream it is given
has another number of reads / bases than the first batch (the same source id must mean the same reads);
(4) batches are 'validated: false' until `mark_validated` is called; `require_validated=True` ignores the others.
To recount, delete the store folder or use another cache directory.
"""
from __future__ import annotations

import datetime
import json
import os
from dataclasses import dataclass, field, asdict

import numpy as np

from . import core
from .settings import ENGINE_VERSION

SCHEMA = "nkmer-countstore-1"


class CacheIntegrityError(RuntimeError):
    pass


@dataclass
class CacheReport:
    kind: str
    source_label: str
    k: int
    n_requested: int
    n_from_cache: int
    n_counted: int
    batches_reused: list = field(default_factory=list)
    batch_written: str = ""
    store_dir: str = ""
    note: str = ""

    def line(self):
        where = self.store_dir or "(no cache directory: counted in memory, nothing kept)"
        return (f"[cache] {self.kind} {self.source_label} k={self.k}: requested {self.n_requested:,}, "
                f"from cache {self.n_from_cache:,}, counted now {self.n_counted:,}; store {where}"
                + (f"; {self.note}" if self.note else ""))

    def as_dict(self):
        return asdict(self)


class CountStore:
    def __init__(self, cache_dir, kind, source_hash, k, source_label=""):
        core.check_k(k)
        self.kind, self.source_hash, self.k, self.source_label = kind, source_hash, int(k), source_label
        self.dir = os.path.join(str(cache_dir), kind, f"{source_hash[:24]}_k{int(k)}")
        self.manifest_path = os.path.join(self.dir, "manifest.json")
        if os.path.exists(self.manifest_path):
            with open(self.manifest_path) as fh:
                self.manifest = json.load(fh)
            if self.manifest.get("schema") != SCHEMA or self.manifest.get("source_hash") != source_hash \
                    or self.manifest.get("k") != int(k):
                raise CacheIntegrityError(f"manifest of {self.dir} does not match the requested source / k")
        else:
            self.manifest = dict(schema=SCHEMA, kind=kind, source_hash=source_hash, source_label=source_label, k=int(k),
                                 engine_version=ENGINE_VERSION, min_count_preserved=1, contigs=None, source_stats=None,
                                 batches=[])
        self._loaded = None

    # -- reading
    def _batches(self, require_validated=False, panel_versions=None):
        return [b for b in self.manifest["batches"]
                if (b.get("validated") or not require_validated)
                and (panel_versions is None or b.get("panel_version", "") in panel_versions)]

    def _load(self, require_validated=False, panel_versions=None):
        key = (bool(require_validated), None if panel_versions is None else tuple(sorted(panel_versions)))
        if self._loaded is not None and self._loaded[0] == key:
            return self._loaded[1]
        ks, cs, hk, hc, hp, used = [], [], [], [], [], []
        for b in self._batches(require_validated, panel_versions):
            f = os.path.join(self.dir, b["file"])
            if not os.path.exists(f) or core.sha256_file(f) != b["sha256"]:
                raise CacheIntegrityError(f"cache batch {f} is missing or changed since it was written; "
                                          "delete the store folder to recount (nothing is recounted silently)")
            z = np.load(f)
            ks.append(z["kmers"])
            cs.append(z["counts"])
            if "hit_idx" in z.files:
                hk.append(z["kmers"][z["hit_idx"]])
                hc.append(z["hit_contig"])
                hp.append(z["hit_pos"])
            used.append(b["file"])
        cat = lambda xs, dt: np.concatenate(xs) if xs else np.zeros(0, dt)
        kmers, counts = cat(ks, core.U64), cat(cs, np.int64)
        o = np.argsort(kmers, kind="stable")
        kmers, counts = kmers[o], counts[o]
        if kmers.size > 1:                     # the same k-mer in two compatible batches must carry the same count
            dup = kmers[1:] == kmers[:-1]
            if dup.any():
                if (counts[1:][dup] != counts[:-1][dup]).any():
                    raise CacheIntegrityError(f"two batches of {self.dir} hold different counts for the same k-mer")
                keep = np.r_[True, ~dup]
                kmers, counts = kmers[keep], counts[keep]
        data = dict(kmers=kmers, counts=counts, hit_kmer=cat(hk, core.U64), hit_contig=cat(hc, np.int32),
                    hit_pos=cat(hp, np.int64), used=used)
        self._loaded = (key, data)
        return data

    def lookup(self, kmers, require_validated=False, panel_versions=None):
        """counts for `kmers` (int64; -1 = not in the store) and the batch files read. panel_versions: only batches
        written for one of these marker-panel versions are used (None = every batch)."""
        d = self._load(require_validated, panel_versions)
        kmers = np.asarray(kmers, core.U64)
        out = np.full(kmers.size, -1, np.int64)
        if d["kmers"].size and kmers.size:
            i = np.searchsorted(d["kmers"], kmers)
            i[i >= d["kmers"].size] = d["kmers"].size - 1
            hit = d["kmers"][i] == kmers
            out[hit] = d["counts"][i[hit]]
        return out, d["used"]

    def hits(self, kmers_sorted, require_validated=False):
        """Stored hit positions of the requested (sorted unique) k-mers: (index into kmers_sorted, contig idx, pos)."""
        d = self._load(require_validated)
        ks = np.asarray(kmers_sorted, core.U64)
        if d["hit_kmer"].size == 0 or ks.size == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.int32), np.zeros(0, np.int64)
        i = np.searchsorted(ks, d["hit_kmer"])
        i[i >= ks.size] = ks.size - 1
        m = ks[i] == d["hit_kmer"]
        return i[m].astype(np.int64), d["hit_contig"][m], d["hit_pos"][m]

    # -- writing
    def add_batch(self, kmers_sorted, counts, target_set_hash="", hits=None, contigs=None, source_stats=None,
                  panel_version=""):
        os.makedirs(self.dir, exist_ok=True)
        if contigs is not None:
            if self.manifest["contigs"] is None:
                self.manifest["contigs"] = list(contigs)
            elif list(contigs) != self.manifest["contigs"]:
                raise CacheIntegrityError("contig list differs from the one stored for this source")
        if source_stats is not None:
            if self.manifest["source_stats"] is None:
                self.manifest["source_stats"] = dict(source_stats)
            elif dict(source_stats) != self.manifest["source_stats"]:
                raise CacheIntegrityError(
                    f"the source given now ({source_stats}) is not the one counted before "
                    f"({self.manifest['source_stats']}) although it has the same source id; counts were NOT stored")
        name = f"batch_{len(self.manifest['batches']) + 1:04d}.npz"
        f = os.path.join(self.dir, name)
        arrays = dict(kmers=np.asarray(kmers_sorted, core.U64), counts=np.asarray(counts, np.int64))
        if hits is not None:
            arrays.update(hit_idx=np.asarray(hits[0], np.int64), hit_contig=np.asarray(hits[1], np.int32),
                          hit_pos=np.asarray(hits[2], np.int64))
        np.savez_compressed(f, **arrays)
        self.manifest["batches"].append(dict(
            file=name, sha256=core.sha256_file(f), target_set_hash=target_set_hash, panel_version=panel_version,
            n_kmers=int(arrays["kmers"].size),
            n_nonzero=int((arrays["counts"] > 0).sum()), has_positions=hits is not None,
            created=datetime.datetime.now().isoformat(timespec="seconds"), engine_version=ENGINE_VERSION,
            validated=False, validated_by="", validated_note=""))
        self._write_manifest()
        self._loaded = None
        return name

    def mark_validated(self, batch_file=None, by="", note=""):
        """Mark one batch (or all) as validated by a named reviewer. The engine never does this by itself."""
        for b in self.manifest["batches"]:
            if batch_file in (None, b["file"]):
                b.update(validated=True, validated_by=by, validated_note=note)
        self._write_manifest()
        self._loaded = None

    def _write_manifest(self):
        tmp = self.manifest_path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(self.manifest, fh, indent=1)
        os.replace(tmp, self.manifest_path)


def reference_counts(kmers, k, reference, cache_dir=None, target_set_hash="", want_pos=True, chunk=1_000_000,
                     require_validated=False, log=None, threads=None):
    """Exact counts (and hit positions) of `kmers` in the reference FASTA at `reference` (a path), through the cache.

    Returns (kmers_sorted_unique, counts, (hit_idx, hit_contig, hit_pos), contig_names, CacheReport)."""
    ks = np.unique(np.asarray(kmers, core.U64))
    reference = str(reference)
    if not os.path.exists(reference):
        raise FileNotFoundError(f"reference FASTA not found: {reference}")
    label = os.path.basename(reference)
    if cache_dir is None:
        res = core.scan_sequences(core.iter_fasta(reference), k, core.KmerIndex(ks), want_pos, chunk, log, threads)
        rep = CacheReport("reference", label, k, int(ks.size), 0, int(ks.size))
        return ks, res.counts, (res.hit_idx, res.hit_contig, res.hit_pos), res.contigs, rep
    os.makedirs(cache_dir, exist_ok=True)
    store = CountStore(cache_dir, "reference", core.sha256_file(reference, memo_dir=cache_dir), k, label)
    counts, used = store.lookup(ks, False)
    if require_validated:
        cv, used = store.lookup(ks, True)
        if ((cv < 0) & (counts >= 0)).any():
            raise CacheIntegrityError(
                f"{int(((cv < 0) & (counts >= 0)).sum()):,} requested k-mers are held only by batches not yet marked "
                f"validated in {store.dir}; validate them (CountStore.mark_validated) or use another cache directory")
    missing = ks[counts < 0]
    written = ""
    if missing.size:
        # a cached reference batch always keeps hit positions (the off-target screen needs them)
        res = core.scan_sequences(core.iter_fasta(reference), k, core.KmerIndex(missing), True, chunk, log, threads)
        written = store.add_batch(missing, res.counts, target_set_hash,
                                  (res.hit_idx, res.hit_contig, res.hit_pos), res.contigs,
                                  dict(n_sequences=res.n_sequences, n_bases=res.n_bases))
        counts, _ = store.lookup(ks, False)
    rep = CacheReport("reference", label, k, int(ks.size), int(ks.size - missing.size), int(missing.size),
                      used, written, store.dir)
    return ks, counts, store.hits(ks), store.manifest["contigs"] or [], rep
