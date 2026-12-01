"""Targets: the ONE interface for repeats, genes, SD blocks, junctions, controls and negatives.

A target = a named sequence, optionally with its interval on the reference. Everything biological is data:
  target_id     plain string, unique (F-C08 / L08 join their copy ids on this string)
  target_type   free string that selects the default estimator (repeat_unit, gene, sd_block, junction, control, negative ...)
  target_class  free string = panel class (e.g. 5S_FULL, MIR430_HAIRPIN, SINGLE_COPY, NEGATIVE; see target_definitions/)
  levels        {level: group}; levels are ordered coarse -> fine in Settings.levels (family / subfamily / locus / copy
                by default; R1..R7 or HOG ids work the same way). The finest level defaults to the target id.
  k_role        optional label K1..K6 (method card M129) - a different axis from target_class, never derived here
  hypothetical  True for a sequence that is NOT expected in the reference (e.g. a hypothetical tandem junction)
miR-430 and 5S unit definitions are separate definition files read through this module; nothing is hard-coded.
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field

from . import core

CONTROL_CLASS = "SINGLE_COPY"
NEGATIVE_CLASS = "NEGATIVE"
# target_type 'context' = an interval that belongs to the target locus but is not a counted copy (e.g. the whole
# array around annotated units): reference occurrences inside it are not off-target; it carries no marker itself.
CONTEXT_TYPE = "context"
_FIXED = ["target_id", "target_type", "target_class", "contig", "start0", "end", "strand", "seq_id", "hypothetical",
          "k_role", "estimator", "note", "haplotype", "context_of", "no_copy_matching"]


@dataclass(frozen=True)
class Target:
    target_id: str
    target_type: str
    target_class: str
    sequence: str
    contig: str = ""
    start0: int = -1
    end: int = -1
    strand: str = "+"
    levels: tuple = ()            # ((level, group), ...)
    hypothetical: bool = False
    k_role: str = ""
    estimator: str = ""
    note: str = ""
    haplotype: str = ""           # for a target without reference coordinates; interval targets take it from their contig
    # F-C07b. context_of: on a `context` row, the class or group label (any level) whose territory the interval is.
    #   An occurrence inside it is on-target for words of that class / group and a COMPETITOR occurrence for every
    #   other word (5S request R1). Empty = a neutral context (never off-target, never competitor: the old behaviour).
    context_of: str = ""
    # no_copy_matching: the copy is excluded from k-mer COPY matching (immunoglobulin / TCR loci, item
    #   KMER.PANEL.I070): its words still count for group dosage, but no presence / non-detection is ever called for it.
    no_copy_matching: bool = False

    @property
    def has_interval(self):
        return bool(self.contig) and self.start0 >= 0 and self.end > self.start0

    def level(self, name):
        return dict(self.levels).get(name, "")


def junction_interval(pos0: int, k: int):
    """Interval [pos0 - (k - 1), pos0 + (k - 1)) : every k-mer inside spans the boundary between pos0 - 1 and pos0."""
    return max(0, pos0 - (k - 1)), pos0 + (k - 1)


class TargetSet:
    def __init__(self, targets, level_order=None):
        self.targets = sorted(targets, key=lambda t: t.target_id)
        ids = [t.target_id for t in self.targets]
        if len(set(ids)) != len(ids):
            dup = sorted({i for i in ids if ids.count(i) > 1})
            raise ValueError(f"duplicate target_id: {dup[:5]}")
        for t in self.targets:
            if not isinstance(t.target_id, str) or not t.target_id:
                raise ValueError("target_id must be a non-empty string")
            if t.has_interval and (t.end - t.start0) != len(t.sequence):
                raise ValueError(f"{t.target_id}: sequence length {len(t.sequence)} != interval length {t.end - t.start0}")
        self.level_order = tuple(level_order) if level_order else None

    def __len__(self):
        return len(self.targets)

    def __iter__(self):
        return iter(self.targets)

    def ids(self):
        return [t.target_id for t in self.targets]

    def hash(self) -> str:
        """Hash of everything that can change a marker table (ids, sequences, intervals, classes, levels)."""
        parts = []
        for t in self.targets:
            parts.append("\x1e".join([t.target_id, t.target_type, t.target_class, t.sequence.upper(), t.contig,
                                      str(t.start0), str(t.end), t.strand, repr(sorted(t.levels)), str(t.hypothetical),
                                      t.haplotype]
                                     + ([f"context_of={t.context_of}"] if t.context_of else [])
                                     + (["no_copy_matching"] if t.no_copy_matching else [])))
        return core.sha256_bytes(*parts)

    def merged(self, other: "TargetSet") -> "TargetSet":
        return TargetSet(list(self.targets) + list(other.targets), self.level_order or other.level_order)

    # ------------------------------------------------------------------ files
    @classmethod
    def from_tsv(cls, path, reference=None, fasta=None, level_order=None):
        """Target definition table. Columns: target_id, target_type, target_class, then either contig + start0 + end
        (0-based half-open; needs `reference`, a path) or seq_id (needs `fasta`), plus strand, hypothetical (0/1),
        k_role, estimator, note, haplotype, context_of (context rows: the class / group whose territory it is),
        no_copy_matching (0/1: immunoglobulin / TCR loci) and any number of `level:<name>` columns. Lines starting with # are comments."""
        fai = core.read_fai(reference) if reference else None
        if reference and fai is None:
            raise FileNotFoundError(f"no .fai next to the reference {reference} (needed to read target intervals)")
        seqs = core.read_fasta_dict(fasta) if fasta else {}
        out = []
        with open(path, newline="") as fh:
            rows = [r for r in csv.reader((l for l in fh if not l.startswith("#")), delimiter="\t")]
        if not rows:
            return cls([], level_order)
        head = rows[0]
        for r in rows[1:]:
            if not any(x.strip() for x in r):
                continue
            d = dict(zip(head, r + [""] * (len(head) - len(r))))
            contig = d.get("contig", "").strip()
            s0 = int(d["start0"]) if d.get("start0", "").strip() else -1
            e = int(d["end"]) if d.get("end", "").strip() else -1
            sid = d.get("seq_id", "").strip()
            if contig and s0 >= 0 and e > s0:
                if fai is None:
                    raise ValueError(f"{d['target_id']}: an interval target needs the reference path")
                if contig not in fai:
                    raise KeyError(f"{d['target_id']}: contig {contig} is not in the reference index")
                seq = core.fetch(reference, fai, contig, s0, e).decode("latin-1")
            elif sid:
                if sid not in seqs:
                    raise KeyError(f"{d['target_id']}: seq_id {sid} is not in {fasta}")
                seq, contig, s0, e = seqs[sid], "", -1, -1
            else:
                raise ValueError(f"{d['target_id']}: give contig + start0 + end, or seq_id")
            levels = tuple((h[6:], d[h].strip()) for h in head if h.startswith("level:") and d.get(h, "").strip())
            out.append(Target(d["target_id"].strip(), d.get("target_type", "").strip(), d.get("target_class", "").strip(),
                              seq, contig, s0, e, d.get("strand", "+").strip() or "+", levels,
                              d.get("hypothetical", "").strip() in ("1", "true", "True", "yes"),
                              d.get("k_role", "").strip(), d.get("estimator", "").strip(), d.get("note", "").strip(),
                              d.get("haplotype", "").strip(), d.get("context_of", "").strip(),
                              d.get("no_copy_matching", "").strip() in ("1", "true", "True", "yes")))
        return cls(out, level_order)

    def to_tsv(self, path, fasta_path=None):
        """Write the definition table (intervals as coordinates; sequence-only targets to `fasta_path`)."""
        lv = []
        for t in self.targets:
            for name, _g in t.levels:
                if name not in lv:
                    lv.append(name)
        if self.level_order:
            lv = [x for x in self.level_order if x in lv] + [x for x in lv if x not in self.level_order]
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t", lineterminator="\n")
            w.writerow(_FIXED + [f"level:{x}" for x in lv])
            for t in self.targets:
                w.writerow([t.target_id, t.target_type, t.target_class, t.contig if t.has_interval else "",
                            t.start0 if t.has_interval else "", t.end if t.has_interval else "", t.strand,
                            "" if t.has_interval else t.target_id, int(t.hypothetical), t.k_role, t.estimator, t.note,
                            t.haplotype, t.context_of, int(t.no_copy_matching)]
                           + [t.level(x) for x in lv])
        if fasta_path:
            with open(fasta_path, "w", newline="\n") as fh:
                for t in self.targets:
                    if not t.has_interval:
                        fh.write(f">{t.target_id}\n{t.sequence}\n")


def read_class_definitions(path) -> dict:
    """Panel class definition file (target_definitions/*.tsv) -> {target_class: row dict}. Data, not code."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader((l for l in fh if not l.startswith("#")), delimiter="\t"))
    return {r["target_class"]: r for r in rows}
