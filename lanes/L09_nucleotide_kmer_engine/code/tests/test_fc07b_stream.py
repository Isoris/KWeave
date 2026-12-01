"""Round F-C07b, work items A and B (+ region-first and bait-extract additions): record sources, read policy,
one pass for several policies, record stores. Synthetic streams only: no WSL, no CRAM, no real read.
Controls carry POS- (known answer) or NEG- (expected nothing / expected refusal) in the test name.
"""
import collections
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import nkmer  # noqa: E402
from nkmer import core, bamio, stream, regions  # noqa: E402
from nkmer.bamio import RecText  # noqa: E402
from nkmer.fixture_depth import ArrayWorld, unmapped, moved, write_fasta_with_fai  # noqa: E402
from nkmer.readers import ReadPolicy  # noqa: E402

K = 31
QS = (0, 20, 25, 30)


def slow_counts(seqs, words, k=K):
    """String oracle: occurrences of canonical words in sequences (a window with a non-ACGT base gives no k-mer)."""
    c = collections.Counter()
    for s in seqs:
        s = s.decode() if isinstance(s, bytes) else s
        for i in range(len(s) - k + 1):
            w = s[i:i + k]
            if set(w) <= set("ACGT"):
                c[min(w, core.revcomp(w))] += 1
    return np.array([c[w] for w in words], np.int64)


def masked(rec, q):
    s = bytearray(rec.seq)
    if q and rec.qual is not None:
        for i, ch in enumerate(rec.qual):
            if ch - 33 < q:
                s[i] = 78
    return bytes(s)


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="nkmer_fc07b_stream_", dir=os.environ.get("TMP"))
        cls.world = ArrayWorld(cls.tmp, seed=11, r_reference=3, unit_bp=600, n_blocks=8, block_bp=2000, controls_per_block=4)
        recs = cls.world.sample(3, depth=6.0, low_quality_share=0.03, duplicate_share=0.2, seed=3)
        # flags of every kind on top: secondary, supplementary, unmapped, QC-fail, second mate
        rng = np.random.default_rng(5)
        out = []
        for i, r in enumerate(recs):
            fl = r.flag
            x = rng.random()
            if x < 0.03:
                fl |= 0x100
            elif x < 0.06:
                fl |= 0x800
            elif x < 0.10:
                r = unmapped(r)
                fl = r.flag
            elif x < 0.13:
                fl |= 0x200
            if i % 2:
                fl |= 0x80
            out.append(RecText((fl,) + tuple(r)[1:]))
        cls.recs = out
        cls.tw, _m, _p = cls.world.unit_words(K)
        cls.cw = cls.world.control_words(K)[:3000]
        cls.words = np.concatenate([cls.tw, cls.cw])
        cls.wstr = core.decode_kmers(cls.words, K).tolist()
        cls.lines = [bamio.format_sam_line(r, 11) for r in cls.recs]
        cls.header = "@HD\tVN:1.6\n" + "".join(f"@SQ\tSN:{c}\tLN:{v[0]}\n" for c, v in core.read_fai(cls.world.reference).items())

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def oracle(self, policy):
        return slow_counts([masked(r, policy.min_base_quality) for r in self.recs if r.seq and not policy.skip(r.flag)], self.wstr)


class TestPositionalRecords(Base):
    def test_POS_bam_records_round_trip_with_placement(self):
        refs = [("chrA", 5000), ("chrB", 3000)]
        rows = [dict(name="a", flag=0, seq="ACGT" * 25, qual=[30] * 100, ref_id=0, pos=100, mapq=60, cigar=[("M", 100)]),
                dict(name="b", flag=16, seq="ACGT" * 25, qual=[30] * 100, ref_id=1, pos=7, mapq=0,
                     cigar=[("S", 10), ("M", 40), ("I", 5), ("M", 20), ("D", 3), ("M", 15), ("H", 9)]),
                dict(name="c", flag=0, seq="ACGT" * 25, qual=None, ref_id=0, pos=900, mapq=13, cigar=[("M", 30), ("N", 500), ("M", 70)]),
                dict(name="d", flag=4, seq="ACGT" * 25, qual=[20] * 100)]
        p = bamio.write_bam(os.path.join(self.tmp, "pos.bam"), rows, references=refs, block_bytes=300)
        header, recs = bamio.read_bam_records(p)
        recs = list(recs)
        self.assertEqual(header["references"], refs)
        self.assertEqual([(r.ref, r.pos0, r.mapq) for r in recs], [("chrA", 100, 60), ("chrB", 7, 0), ("chrA", 900, 13), ("*", -1, 0)])
        self.assertEqual(recs[1].cigar, (("S", 10), ("M", 40), ("I", 5), ("M", 20), ("D", 3), ("M", 15), ("H", 9)))
        self.assertEqual(recs[1].end, 7 + 40 + 20 + 3 + 15)
        self.assertEqual(recs[1].clips, (10, 9))
        self.assertEqual(bamio.aligned_blocks(recs[1].pos0, recs[1].cigar), [(7, 67), (70, 85)])
        self.assertEqual(bamio.aligned_blocks(recs[2].pos0, recs[2].cigar), [(900, 930), (1430, 1500)])
        self.assertIsNone(recs[2].qual)
        self.assertEqual(recs[3].end, -1)
        # the sequence-only reader is unchanged
        _h, old = bamio.read_bam(p)
        self.assertEqual([x[0] for x in old], [0, 16, 0, 4])

    def test_NEG_damaged_bam_still_raises_through_the_positional_reader(self):
        p = bamio.write_bam(os.path.join(self.tmp, "ok.bam"), [("a", 4, "ACGT" * 30, [30] * 120)] * 50, block_bytes=400)
        raw = open(p, "rb").read()
        q = os.path.join(self.tmp, "cut.bam")
        open(q, "wb").write(raw[:len(raw) // 2])
        with self.assertRaises(nkmer.BamFormatError):
            list(bamio.read_bam_records(q)[1])
        open(q, "wb").write(raw[:-len(bamio.EOF_BLOCK)])
        with self.assertRaises(nkmer.BamFormatError):
            list(bamio.read_bam_records(q)[1])

    def test_POS_sam_text_layouts(self):
        full = b"r1\t99\tchrS\t101\t37\t5M2D5M\t=\t300\t200\tACGTACGTAC\tIIIIIIIIII\tNM:i:0\n"
        r = bamio.parse_sam_line(full)
        self.assertEqual((r.flag, r.ref, r.pos0, r.mapq, r.end, r.seq, r.qual, r.qual_offset), (99, "chrS", 100, 37, 112, b"ACGTACGTAC", b"IIIIIIIIII", 33))
        f = full.rstrip(b"\n").split(b"\t")
        self.assertEqual(tuple(bamio.parse_sam_line(b"\t".join(f[:6] + f[9:11]))), tuple(r))
        self.assertEqual(tuple(bamio.parse_sam_line(b"\t".join(f[1:6] + f[9:11])))[:7], tuple(r)[:7])
        r3 = bamio.parse_sam_line(b"\t".join([f[1], f[9], f[10]]))
        self.assertEqual((r3.flag, r3.seq, r3.ref, r3.pos0), (99, b"ACGTACGTAC", "*", -1))
        self.assertEqual(bamio.parse_sam_line(b"4\t*\t*").seq, b"")
        self.assertEqual(tuple(bamio.parse_sam_line(bamio.format_sam_line(r))), tuple(r))
        self.assertEqual(len(list(bamio.read_sam_text([b"@HD\tVN:1.6\n", full, b"\n"]))), 1)

    def test_NEG_bad_sam_text_is_refused(self):
        for bad in (b"a\tb\n", b"r\tx\tchr\t1\t0\t5M\tACGTA\tIIIII\n", b"r\t0\tchr\t1\t0\t5Q\tACGTA\tIIIII\n"):
            with self.assertRaises(nkmer.BamFormatError):
                bamio.parse_sam_line(bad)


class TestReadPolicyRequireFlags(Base):
    def test_key_without_requirement_is_the_old_text(self):
        """Stores written before the field existed (the three-fish pilot) keep their identity."""
        self.assertEqual(ReadPolicy(0, 0x900, False, "both").key(), "minQ=0|drop=0x900|dup=drop|pair=both")
        self.assertEqual(ReadPolicy().key(), "minQ=0|drop=0x900|dup=keep|pair=both")
        self.assertEqual(ReadPolicy(20, require_flags=0x400).key(), "minQ=20|drop=0x900|dup=keep|pair=both|require=0x400")
        self.assertEqual(nkmer.Settings().require_flags, 0)

    def test_skip_and_NEG_impossible_policies(self):
        dup = ReadPolicy(require_flags=0x400)
        self.assertFalse(dup.skip(0x400))
        self.assertTrue(dup.skip(0))
        self.assertTrue(dup.skip(0x400 | 0x100))
        with self.assertRaises(ValueError):
            ReadPolicy(require_flags=0x400, keep_duplicates=False)
        with self.assertRaises(ValueError):
            ReadPolicy(require_flags=0x100)

    def test_POS_duplicates_in_equals_nondup_plus_duponly_and_all_are_cached(self):
        cache = os.path.join(self.tmp, "cache_additive")
        pols = []
        for q in QS:
            pols += [ReadPolicy(q, 0x900, True), ReadPolicy(q, 0x900, False), ReadPolicy(q, 0x900, True, "both", 0x400)]
        src = stream.ListSource(self.recs, "fish|additive")
        res = nkmer.scan_records(src, K, self.words, pols, cache_dir=cache, panel_version="pv1", batch_reads=97)
        self.assertEqual(src.opened, 1)
        for q in QS:
            keep, nondup, duponly = (res["counts"][p] for p in pols[3 * QS.index(q):3 * QS.index(q) + 3])
            self.assertTrue((keep == nondup + duponly).all(), q)
            self.assertGreater(int(duponly.sum()), 0)
            for p, c in zip(pols[3 * QS.index(q):3 * QS.index(q) + 3], (keep, nondup, duponly)):
                self.assertTrue((c == self.oracle(p)).all(), p.key())
        # second call: nothing counted, stream never opened, the duplicates-only stores answer too
        res2 = nkmer.scan_records(src, K, self.words, pols, cache_dir=cache, panel_version="pv1")
        self.assertEqual(src.opened, 1)
        self.assertFalse(res2["stream_opened"])
        for p in pols:
            self.assertEqual(res2["reports"][p].n_counted, 0)
            self.assertTrue((res2["counts"][p] == res["counts"][p]).all())
        # the plain count_reads answers the duplicates-only policy from the same store without a stream
        c, rep = nkmer.count_reads(self.words, K, lambda: (_ for _ in ()).throw(RuntimeError("STREAM OPENED")), cache_dir=cache,
                                   source_id="fish|additive", policy=ReadPolicy(20, 0x900, True, "both", 0x400), panel_version="pv1",
                                   read_source="full")
        self.assertEqual(rep.n_counted, 0)
        self.assertTrue((c == res["counts"][pols[5]]).all())

    def test_NEG_another_policy_or_panel_version_is_never_answered_from_a_store(self):
        cache = os.path.join(self.tmp, "cache_identity")
        src = stream.ListSource(self.recs, "fish|identity")
        nkmer.scan_records(src, K, self.words, [ReadPolicy(0, 0x900, False)], cache_dir=cache, panel_version="pv1")
        for pol, pv in ((ReadPolicy(0, 0x900, True), "pv1"), (ReadPolicy(20, 0x900, False), "pv1"),
                        (ReadPolicy(0, 0x900, False, "first_only"), "pv1"), (ReadPolicy(0, 0x900, False), "pv2")):
            n0 = src.opened
            r = nkmer.scan_records(src, K, self.words, [pol], cache_dir=cache, panel_version=pv)
            self.assertEqual(src.opened, n0 + 1, (pol.key(), pv))
            self.assertEqual(r["reports"][pol].n_from_cache, 0)

    def test_POS_quality_masking_is_identical_for_target_and_control_words(self):
        nt = self.tw.size
        seen = {}
        for q in QS:
            p = ReadPolicy(q, 0x900, True)
            c = nkmer.scan_records(stream.ListSource(self.recs, "fish|q"), K, self.words, [p])["counts"][p]
            o = self.oracle(p)
            self.assertTrue((c[:nt] == o[:nt]).all(), f"target words, Q{q}")
            self.assertTrue((c[nt:] == o[nt:]).all(), f"control words, Q{q}")
            seen[q] = (int(c[:nt].sum()), int(c[nt:].sum()))
        # masking removes words of both sets, monotonically, and by a similar share (same stream, same rule)
        for a, b in zip(QS[:-1], QS[1:]):
            self.assertGreaterEqual(seen[a][0], seen[b][0])
            self.assertGreaterEqual(seen[a][1], seen[b][1])
        lt, lc = 1 - seen[20][0] / seen[0][0], 1 - seen[20][1] / seen[0][1]
        self.assertGreater(lt, 0.2)
        self.assertLess(abs(lt - lc), 0.1)


class TestCramSourceThroughAFakeStream(Base):
    def source(self, **kw):
        calls = dict(stream=0, header=0)
        header = kw.pop("_header", self.header)

        def sf():
            calls["stream"] += 1
            return iter(self.lines)

        def hf():
            calls["header"] += 1
            return header
        path = os.path.join(self.tmp, "fake.cram")
        if not os.path.exists(path):
            open(path, "wb").write(b"CRAM fake file: never decoded in a test")
        s = nkmer.CramSource(path, reference=kw.pop("reference", self.world.reference), sample="FISH", stream_factory=sf,
                             header_factory=hf, **kw)
        return s, calls

    def n_primary(self, drop=0x900):
        return sum(1 for r in self.recs if not r.flag & drop)

    def test_POS_parsing_flags_masking_and_counts_equal_the_oracle(self):
        for pol in (ReadPolicy(), ReadPolicy(25, 0x900, False), ReadPolicy(0, 0x900, True, "first_only"),
                    ReadPolicy(30, 0x900, True, "both", 0x400)):
            s, _c = self.source(policy=pol, expected_records=sum(1 for r in self.recs if not r.flag & 0x900 and
                                                                 (r.flag & pol.require_flags) == pol.require_flags))
            c, _rep = nkmer.count_reads(self.words, K, s)
            self.assertTrue((c == self.oracle(pol)).all(), pol.key())
            st = s.stats()
            self.assertEqual(st["read_source"], "full")
            self.assertGreater(st["filtered_in_python"], 0)        # the fake stream holds secondary / supplementary lines
        s, _c = self.source()
        list(s.records())
        self.assertEqual(s.n_records, self.n_primary())
        self.assertEqual(s.n_duplicates, sum(1 for r in self.recs if not r.flag & 0x900 and r.flag & 0x400))
        self.assertEqual(s.n_unmapped, sum(1 for r in self.recs if not r.flag & 0x900 and r.flag & 0x4))

    def test_NEG_reference_mismatch_is_refused_before_any_record(self):
        other = write_fasta_with_fai(os.path.join(self.tmp, "other.fa"), {"chrS": "ACGT" * 1000})
        s, calls = self.source(reference=other)
        with self.assertRaises(nkmer.ReferenceMismatchError):
            nkmer.count_reads(self.words, K, s)
        self.assertEqual(calls["stream"], 0)
        s, calls = self.source(_header="@HD\tVN:1.6\n@SQ\tSN:chrOther\tLN:5\n")
        with self.assertRaises(nkmer.ReferenceMismatchError):
            list(s.records())
        s, calls = self.source(_header="@HD\tVN:1.6\n")
        with self.assertRaises(nkmer.ReferenceMismatchError):
            list(s.records())

    def test_NEG_wrong_record_total_raises_and_nothing_is_stored(self):
        cache = os.path.join(self.tmp, "cache_count")
        s, _c = self.source(expected_records=self.n_primary() + 1)
        with self.assertRaises(nkmer.RecordCountError):
            nkmer.count_reads(self.words, K, s, cache_dir=cache)
        ident = f"{s.source_id}||policy:{s.policy.key()}"
        st = nkmer.CountStore(cache, "reads", core.sha256_bytes(ident), K, ident)
        self.assertEqual(st.manifest["batches"], [])

    def test_POS_complete_store_answers_without_a_recount(self):
        cache = os.path.join(self.tmp, "cache_cram")
        s, calls = self.source(expected_records=self.n_primary())
        c1, r1 = nkmer.count_reads(self.words, K, s, cache_dir=cache, panel_version="p")
        c2, r2 = nkmer.count_reads(self.words, K, s, cache_dir=cache, panel_version="p")
        self.assertEqual((calls["stream"], calls["header"]), (1, 1))
        self.assertEqual((r1.n_counted, r2.n_counted, r2.n_from_cache), (self.words.size, 0, self.words.size))
        self.assertTrue((c1 == c2).all())
        _c3, r3 = nkmer.count_reads(self.words, K, s, cache_dir=cache, panel_version="other")
        self.assertEqual(calls["stream"], 2)
        self.assertEqual(r3.n_from_cache, 0)

    def test_dry_mode_prints_the_exact_command_and_runs_nothing(self):
        s, calls = self.source(samtools_threads=6)
        d = s.dry_run()
        self.assertEqual(d["command"], "export REF_PATH=/nonexistent REF_CACHE=/nonexistent; set -o pipefail; "
                         f"samtools view -@6 -F 0x900 -T '{nkmer.cramsource.wsl_path(self.world.reference)}' - | cut -f1-6,10,11")
        self.assertIn("CRAM bytes written by Windows", d["stdin"])
        self.assertEqual(calls, dict(stream=0, header=0))
        self.assertEqual(nkmer.cramsource.wsl_path(r"D:\a b\x.cram"), "/mnt/d/a b/x.cram")
        reg = [("chrS", 100, 900), ("chrS", 5000, 6000)]
        bed = os.path.join(self.tmp, "r.bed")
        s, _c = self.source(mode="regions", regions=reg, include_unmapped=True, regions_bed=bed, policy=ReadPolicy(0, 0x900, True, "both", 0x400))
        d = s.dry_run(write_bed=True)
        self.assertEqual(d["read_source"], "regions+unmapped")
        self.assertIn("-M -L '" + nkmer.cramsource.wsl_path(bed) + "'", d["command"])
        self.assertIn("-F 0x900 -f 0x400", d["command"])
        self.assertIn("'*'; }", d["command"])
        self.assertEqual(open(bed).read(), "chrS\t100\t900\nchrS\t5000\t6000\n")
        self.assertEqual((d["n_regions"], d["regions_bp"], d["index_present"]), (2, 1800, False))

    def test_NEG_the_builtin_launcher_needs_an_explicit_go_and_a_reference(self):
        path = os.path.join(self.tmp, "fake2.cram")
        open(path, "wb").write(b"CRAM")
        with self.assertRaises(PermissionError):
            list(nkmer.CramSource(path, reference=self.world.reference).records())
        with self.assertRaises(NotImplementedError):
            list(nkmer.CramSource(path))
        with self.assertRaises(ValueError):
            nkmer.CramSource(path, reference=self.world.reference, mode="regions")
        with self.assertRaises(ValueError):
            nkmer.CramSource(path, reference=self.world.reference, mode="regions", regions=[("chrS", 500, 900), ("chrS", 100, 600)])

    def test_read_source_is_part_of_the_identity(self):
        reg = [("chrS", 100, 900)]
        ids = {self.source()[0].source_id, self.source(mode="regions", regions=reg)[0].source_id,
               self.source(mode="regions", regions=reg, include_unmapped=True)[0].source_id,
               self.source(mode="regions", regions=[("chrS", 100, 901)])[0].source_id}
        self.assertEqual(len(ids), 4)


class TestRegionFirstAndSlices(Base):
    def region_source(self, regs, unm, keep=None):
        sel = list(regions.select_records(self.recs, regs, unm))
        lines = [bamio.format_sam_line(r, 8) for r in sel]
        path = os.path.join(self.tmp, "fake.cram")
        open(path, "wb").write(b"CRAM fake")
        return nkmer.CramSource(path, reference=self.world.reference, sample="FISH", mode="regions", regions=regs,
                                include_unmapped=unm, stream_factory=lambda: iter(lines), header_factory=lambda: self.header,
                                keep_slice=keep), sel

    def test_POS_region_stream_counts_and_kept_slice(self):
        w = self.world
        regs = nkmer.merge_regions([(w.contig, w.A0, w.A1)] + [c[:3] for c in w.controls], pad=300,
                                   contig_lengths={w.contig: w.ref.size})
        self.assertEqual(regs, sorted(regs))
        self.assertTrue(all(a[2] < b[1] for a, b in zip(regs[:-1], regs[1:])))
        pol = ReadPolicy(0, 0x900, True)
        keep = os.path.join(self.tmp, "slice_FISH.sam.gz")
        src, sel = self.region_source(regs, True, keep)
        self.assertEqual(src.read_source, "regions+unmapped")
        res = nkmer.scan_records(src, K, self.words, [pol])
        want = slow_counts([r.seq for r in sel if r.seq and not pol.skip(r.flag)], self.wstr)
        self.assertTrue((res["counts"][pol] == want).all())
        self.assertEqual(res["read_source"], "regions+unmapped")
        self.assertIn("read_source regions+unmapped", res["reports"][pol].note)
        man = nkmer.store_manifest(keep)
        self.assertEqual((man["kind"], man["read_source"], man["records_kept"], man["drop_flags"]), ("slice", "regions+unmapped", src.n_records, 0x900))
        self.assertEqual([tuple(x) for x in man["regions"]], regs)
        self.assertEqual(len(man["md5"]), 32)
        # a later panel in the same regions is counted from the slice: no access to the big file
        ss = nkmer.StoreSource(keep)
        again = nkmer.scan_records(ss, K, self.cw, [ReadPolicy(20, 0x900, False)])
        direct = slow_counts([masked(r, 20) for r in sel if r.seq and not ReadPolicy(20, 0x900, False).skip(r.flag)],
                             core.decode_kmers(self.cw, K).tolist())
        self.assertTrue((again["counts"][ReadPolicy(20, 0x900, False)] == direct).all())
        self.assertEqual(ss.read_source, "regions+unmapped")
        # NEG-: a slice never answers a policy that keeps flags the slice dropped; a changed file is refused
        with self.assertRaises(nkmer.StorePolicyError):
            nkmer.scan_records(ss, K, self.cw, [ReadPolicy(0, 0x100, True)])
        with open(keep, "ab") as fh:
            fh.write(b"x")
        with self.assertRaises(nkmer.StorePolicyError):
            nkmer.StoreSource(keep)

    def test_POS_NEG_region_parity_recovers_the_planted_misplacement_per_cell(self):
        """Target reads are planted as mis-placed (outside the regions) or unmapped: the parity table must show the
        planted loss per cell, the control words must not move, and only the cell without loss passes."""
        w = ArrayWorld(self.tmp, seed=23, r_reference=4, unit_bp=1500, n_blocks=8, block_bp=3000, controls_per_block=5)
        base = w.sample(4, depth=20.0, error_rate=0.0, gc_bias=False, seed=9)
        tw, mult, _p = w.unit_words(K)
        cw = w.control_words(K)
        words = np.concatenate([tw, cw])
        cls = np.array(["target"] * tw.size + ["control"] * cw.size)
        regs = nkmer.merge_regions([(w.contig, w.A0, w.A1)] + [c[:3] for c in w.controls], pad=50,
                                   contig_lengths={w.contig: w.ref.size})
        gap = next(e for (_c, _s, e), (_c2, s, _e2) in zip(regs[:-1], regs[1:]) if s - e >= 190) + 20   # a read here lies outside every region
        pol = ReadPolicy()
        in_array = [i for i, r in enumerate(base) if w.A0 <= r.pos0 and r.end <= w.A1]
        rng = np.random.default_rng(3)

        def est(c):
            return {"target_units": 4 * c[:tw.size].sum() / (4 * np.median(c[tw.size:]) * tw.size)}
        for mis, unm in ((0.0, 0.0), (0.05, 0.0), (0.0, 0.10), (0.20, 0.10)):
            recs = list(base)
            pick = rng.permutation(in_array)
            n_mis, n_unm = int(round(mis * len(in_array))), int(round(unm * len(in_array)))
            for i in pick[:n_mis]:
                recs[i] = moved(recs[i], w.contig, gap)
            for i in pick[n_mis:n_mis + n_unm]:
                recs[i] = unmapped(recs[i])
            c = {}
            for name, sel in (("full", recs), ("regions", list(regions.select_records(recs, regs, False))),
                              ("regions+unmapped", list(regions.select_records(recs, regs, True)))):
                c[name] = nkmer.scan_records(stream.ListSource(sel, name, name), K, words, [pol])["counts"][pol]
            self.assertTrue((c["full"] == nkmer.scan_records(stream.ListSource(base, "b"), K, words, [pol])["counts"][pol]).all())
            par = nkmer.region_parity(cls, c["full"], c["regions"], c["regions+unmapped"], estimator=est, sample=f"mis{mis}_unm{unm}")
            g = par.set_index(["read_source", "name"])
            cell = f"misplaced {mis}, unmapped {unm}"
            self.assertAlmostEqual(g.loc[("regions", "target"), "share_recovered"], 1 - mis - unm, delta=0.02, msg=cell)
            self.assertAlmostEqual(g.loc[("regions+unmapped", "target"), "share_recovered"], 1 - mis, delta=0.02, msg=cell)
            self.assertEqual(g.loc[("regions", "control"), "share_recovered"], 1.0, cell)
            self.assertEqual(int(par.n_words_with_gain.fillna(0).sum()), 0, cell)
            self.assertAlmostEqual(g.loc[("regions", "target_units"), "relative_change"], -(mis + unm), delta=0.02, msg=cell)
            v = par.drop_duplicates("read_source").set_index("read_source").verdict_proposed_criterion
            self.assertEqual(v["regions"].startswith("PASS"), mis == 0 and unm == 0, cell)
            self.assertEqual(v["regions+unmapped"].startswith("PASS"), mis == 0, cell)

    def test_read_source_table_says_where_region_mode_is_not_valid(self):
        T = [nkmer.Target("gar_copy", "repeat_unit", "X", "ACGT" * 10, "C_gar_LG01", 0, 40),
             nkmer.Target("mac_copy", "repeat_unit", "X", "ACGT" * 10, "C_mac_LG01", 0, 40),
             nkmer.Target("seq_only", "repeat_unit", "X", "ACGT" * 10),
             nkmer.Target("sat_copy", "repeat_unit", "SAT", "ACGT" * 10, "C_gar_LG02", 0, 40)]
        t = nkmer.read_source_table(T, ["C_gar_LG01", "C_gar_LG02"], collapsed={"SAT"}).set_index("target_id")
        self.assertTrue(t.loc["gar_copy", "read_source"].startswith("regions+unmapped allowed"))
        for tid, word in (("mac_copy", "not in the reference the reads were aligned to"), ("seq_only", "no interval"), ("sat_copy", "collapsed")):
            self.assertEqual(t.loc[tid, "read_source"], "full decode required")
            self.assertIn(word, t.loc[tid, "reason"])

    def test_expected_slice_arithmetic(self):
        e = nkmer.expected_slice([("c", 0, 1_000_000), ("c", 5_000_000, 5_000_200)], mean_depth=10, read_length=100, n_unmapped=50_000,
                                 genome_bp=1_000_000_000, file_bytes=5_000_000_000, total_records=75_000_000)
        self.assertEqual(e["records"], 100_020 + 50_000)
        self.assertEqual(e["text_bytes"], e["records"] * 260)
        self.assertEqual(e["containers_total"], 7500)
        self.assertEqual(e["containers_touched"], int(1_000_000 / (1e9 / 7500)) + 1 + 1 + 5)
        self.assertAlmostEqual(e["seconds_read"], e["bytes_read"] / 3.4e6, delta=0.1)


class TestBaitExtract(Base):
    def test_POS_bait_extract_then_count_equals_direct_counting_for_every_word_and_policy(self):
        extra = core.kmers_of(self.world.right[:4000].tobytes(), K)[0]                 # a second panel in the bait set
        bait = nkmer.BaitSet({"target": self.tw, "control": self.cw, "panel2": extra}, K)
        src = stream.ListSource(self.recs, "fish|bait", "full", 0x900)
        store = os.path.join(self.tmp, "bait_FISH.sam.gz")
        man = nkmer.bait_extract(src, bait, store, reference=self.world.reference)
        n_in = sum(1 for r in self.recs if r.seq)
        self.assertEqual((man["records_in"], man["kind"], man["bait_hash"], man["read_source"]), (n_in, "bait", bait.hash, "full"))
        self.assertLess(man["records_kept"], n_in)
        self.assertGreater(man["records_kept"], 0)
        ss = nkmer.StoreSource(store)
        pols = [ReadPolicy(q, 0x900, d, "both", r) for q in QS for d, r in ((True, 0), (False, 0), (True, 0x400))]
        for words in (bait.kmers, self.tw, extra[::3]):
            ss.check_panel(words, K, bait)
            a = nkmer.scan_records(ss, K, words, pols, bait=bait)["counts"]
            b = nkmer.scan_records(stream.ListSource(self.recs, "direct", "full", 0x900), K, words, pols)["counts"]
            for p in pols:
                self.assertTrue((a[p] == b[p]).all(), p.key())
        self.assertTrue((a[pols[0]] == slow_counts([r.seq for r in self.recs if r.seq and not pols[0].skip(r.flag)],
                                                   core.decode_kmers(extra[::3], K).tolist())).all())
        # placement survives the store (junction-spanning checks and depth run on it)
        kept = list(ss.records())
        self.assertTrue(any(r.pos0 >= 0 and r.cigar for r in kept))
        self.assertEqual(kept[0].qual_offset, 33)
        # second extraction: complete store, stream not opened
        n0 = src.opened
        nkmer.bait_extract(src, bait, store, reference=self.world.reference)
        self.assertEqual(src.opened, n0)

    def test_NEG_panel_outside_the_bait_set_is_refused(self):
        bait = nkmer.BaitSet({"target": self.tw}, K)
        store = os.path.join(self.tmp, "bait_small.sam.gz")
        nkmer.bait_extract(stream.ListSource(self.recs, "fish|bait2", "full", 0x900), bait, store)
        ss = nkmer.StoreSource(store)
        self.assertEqual(ss.check_panel(self.tw, K), self.tw.size)                      # the panel IS the bait set (hash)
        self.assertEqual(ss.check_panel(self.tw[:50], K, bait), 50)                     # a subset, checked word by word
        with self.assertRaises(nkmer.BaitContainmentError) as cm:
            ss.check_panel(np.concatenate([self.tw[:50], self.cw[:7]]), K, bait)
        self.assertIn("7 of 57", str(cm.exception))
        with self.assertRaises(nkmer.BaitContainmentError):
            ss.check_panel(self.tw[:50], K)                                             # no BaitSet given: cannot be checked
        with self.assertRaises(nkmer.BaitContainmentError):
            ss.check_panel(self.tw, 25, bait)
        with self.assertRaises(nkmer.StorePolicyError):                                 # another bait set on the same path
            nkmer.BaitExtractor(nkmer.BaitSet({"x": self.cw}, K), store, "fish|bait2", "full", 0x900)

    def test_POS_reverse_strand_reads_are_kept_and_NEG_reads_without_a_word_are_not(self):
        w = core.decode_kmers(self.tw[:1], K)[0]
        fwd, rev = ("TTT" + w + "GGG").encode(), ("CCC" + core.revcomp(w) + "AAA").encode()
        none = b"ACGTACGTAC" * 8
        bait = nkmer.BaitSet(self.tw[:1], K)
        self.assertEqual(bait.hit_mask([fwd, rev, none, w[:-1].encode() + b"N", b""]).tolist(), [True, True, False, False, False])


if __name__ == "__main__":
    unittest.main()
