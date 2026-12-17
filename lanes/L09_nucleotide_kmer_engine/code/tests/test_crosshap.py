"""Cross-haplotype shared-word table (nkmer.crosshap, 17 Dec 2026): planted fixtures with hand-computed answers.

Fixtures: canonical words on both strands, identical copies, no sharing, short copy, unknown bases (N), equal ids on
both haplotypes, family / specific / other words against a genome background, array unions (each copy once), ties of
best partners, the dinucleotide shuffle, invariance to shards and to the sparse / dense product switch, coverage."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from nkmer import crosshap as X  # noqa: E402
from nkmer import core  # noqa: E402

K = 11
HAP = {"Gar": "C_gar_", "Mac": "C_mac_"}


def rc(s):
    return core.revcomp(s)


def words(s, k=K):
    """Naive canonical word set (independent of core.canonical_kmers)."""
    out = set()
    for i in range(len(s) - k + 1):
        w = s[i:i + k].upper()
        if set(w) <= set("ACGT"):
            out.add(min(w, rc(w)))
    return out


def rand(rng, n):
    return "".join(rng.choice(list("ACGT"), n))


def settings(**kw):
    s = dict(X.SETTINGS)
    s.update(n_shards=1, n_scan_groups=1, bitset_bits=20)
    s.update(kw)
    return s


@pytest.fixture(scope="module")
def fx():
    rng = np.random.default_rng(7)
    A, F, O, B, Z = rand(rng, 80), rand(rng, 70), rand(rng, 60), rand(rng, 90), rand(rng, 50)
    Zm = rand(rng, 50)
    sp = lambda n: rand(rng, n)
    # Gar: A, F (copy F1), F again (copy F2), O, B, short copy, N copy
    g_parts = [("A_g", A), ("sp", sp(40)), ("F1", F), ("sp", sp(40)), ("F2", F), ("sp", sp(40)), ("O_g", O), ("sp", sp(40)),
               ("B_g", B), ("sp", sp(40)), ("S_g", "ACGTA"), ("sp", sp(40)), ("N_g", "N" * 20), ("sp", sp(40)), ("Z_g", Z), ("sp", sp(30))]
    # Mac: revcomp(A) (other strand), F once, O + an extra O outside any copy, B lower case (repeat), Zm (no sharing)
    m_parts = [("A_m", rc(A)), ("sp", sp(40)), ("F_m", F), ("sp", sp(40)), ("O_m", O), ("sp", sp(40)), ("O_extra", O), ("sp", sp(40)),
               ("B_m", B.lower()), ("sp", sp(40)), ("Z_m", Zm), ("sp", sp(30))]

    def lay(parts, contig, hap):
        seq, rows, o = "", [], 0
        for name, s in parts:
            if name not in ("sp", "O_extra"):
                rows.append(dict(copy_id=f"{hap}:{name}", haplotype=hap, native_id=name.split("_")[0], contig=contig, start0=o,
                                 end=o + len(s), strand="+", has_gene_model="yes", role="cluster_member"))
            seq += s
            o += len(s)
        return seq, rows

    gs, gr = lay(g_parts, "C_gar_1", "Gar")
    ms, mr = lay(m_parts, "C_mac_1", "Mac")
    copies = pd.DataFrame(gr + mr)
    src = X.DictSource({"C_gar_1": gs, "C_mac_1": ms})
    arrays = pd.DataFrame([("GA1", "Gar", "Gar:A_g"), ("GA1", "Gar", "Gar:F1"), ("GA2", "Gar", "Gar:F2"), ("GA2", "Gar", "Gar:O_g"),
                           ("GA2", "Gar", "Gar:F1"), ("MA1", "Mac", "Mac:A_m"), ("MA1", "Mac", "Mac:F_m"), ("MA2", "Mac", "Mac:O_m"),
                           ("MA3", "Mac", "Mac:Z_m")], columns=["cluster_id", "haplotype", "copy_id"])
    return dict(A=A, F=F, O=O, B=B, Z=Z, Zm=Zm, copies=copies, src=src, arrays=arrays, gs=gs, ms=ms)


def _run(fx, background=True, **kw):
    seqd = X.load_sequences(fx["copies"], None, fx["src"], bases=("gene_span",))
    seqs, labels, reasons = seqd["gene_span"]
    st = settings(**kw)
    eng, bg, _ = X.run_basis(fx["copies"], seqs, labels, reasons, fx["arrays"], K, background_source=fx["src"] if background else None,
                             hap_prefix=HAP, settings=st, log=lambda *_: None)
    cat = pd.DataFrame(dict(cluster_a=["GA2"], cluster_b=["MA1"]))
    lab = {"GA1": "FAM1", "GA2": "FAM2", "MA1": "FAM1", "MA2": "FAM2", "MA3": "FAM3"}
    anchors = pd.DataFrame(dict(pair_id=["anc1"], scope=["flank"], copy_gar=["Gar:A_g"], copy_mac=["Mac:A_m"]))
    t = X.build_tables(eng, "gene_span", catalogue_pairs=cat, cluster_label=lab, anchor_pairs=anchors, settings=st)
    return eng, t


def _pair(t, a, b):
    p = t["pairs"]
    r = p[(p.copy_gar == a) & (p.copy_mac == b)]
    return r.iloc[0] if len(r) else None


def _copy(t, c):
    return t["copies"].set_index("copy_id").loc[c]


def test_canonical_words_both_strands(fx):
    _e, t = _run(fx)
    r = _pair(t, "Gar:A_g", "Mac:A_m")
    n = len(words(fx["A"]))
    assert r.n_shared == n and r.n_words_gar == n and r.n_words_mac == n
    assert r.jaccard == 1.0 and r.containment_gar_in_mac == 1.0 and r.containment_mac_in_gar == 1.0
    assert r.reciprocal_best == "yes"


def test_specific_family_other_classes_against_genome(fx):
    _e, t = _run(fx)
    a = _pair(t, "Gar:A_g", "Mac:A_m")
    assert a.n_shared_specific_bg_genome == len(words(fx["A"])) and a.n_shared_family_panel == 0 and a.n_shared_other_bg_genome == 0
    f = _pair(t, "Gar:F1", "Mac:F_m")            # F is in two Gar copies at two positions -> family
    assert f.n_shared_family_panel == len(words(fx["F"])) and f.n_shared_specific_bg_genome == 0
    o = _pair(t, "Gar:O_g", "Mac:O_m")           # O occurs once more in the Mac genome outside any copy -> other
    assert o.n_shared_other_bg_genome == len(words(fx["O"])) and o.n_shared_specific_bg_genome == 0 and o.n_shared_family_panel == 0
    # the three classes are exclusive and add up to the shared words
    p = t["pairs"]
    assert (p.n_shared_specific_bg_genome + p.n_shared_family_panel + p.n_shared_other_bg_genome == p.n_shared).all()


def test_panel_background_is_named_and_differs(fx):
    _e, t = _run(fx, background=False)
    o = _pair(t, "Gar:O_g", "Mac:O_m")           # without the genome the extra O on Mac is not seen: specific vs the panel
    assert "n_shared_specific_bg_panel" in t["pairs"].columns and "n_shared_specific_bg_genome" not in t["pairs"].columns
    assert o.n_shared_specific_bg_panel == len(words(fx["O"]))
    assert pd.isna(_copy(t, "Gar:A_g").n_words_in_other_haplotype_genome)


def test_identical_copies_and_repeat_share(fx):
    _e, t = _run(fx)
    b = _pair(t, "Gar:B_g", "Mac:B_m")           # identical sequence, Mac side lower case (soft-masked)
    assert b.jaccard == 1.0 and b.n_shared_in_repeat == b.n_shared == len(words(fx["B"]))
    assert _copy(t, "Mac:B_m").n_words_in_repeat == len(words(fx["B"])) and _copy(t, "Gar:B_g").n_words_in_repeat == 0


def test_no_sharing_is_not_found_and_short_and_n_are_not_testable(fx):
    _e, t = _run(fx)
    z = _copy(t, "Mac:Z_m")
    assert z.state == "NOT_FOUND" and "not found" in z.state_reason and z.n_partner_copies == 0
    s = _copy(t, "Gar:S_g")
    assert s.state == "NOT_TESTABLE" and "shorter than k" in s.state_reason
    n = _copy(t, "Gar:N_g")
    assert n.state == "NOT_TESTABLE" and "unknown bases" in n.state_reason
    assert pd.isna(n.n_words) and pd.isna(s.n_words)          # missing is never 0
    arr = t["arrays"].set_index("cluster_id")
    assert arr.loc["MA3", "state"] == "NOT_FOUND"


def test_unknown_bases_break_windows():
    seq = "ACGTACGTACG" + "N" + "TTGCATGCATG"
    cs = X.CopySeq([seq.encode()], [0])
    w, idx, rep, g = cs.windows(K)
    assert sorted(core.decode_kmers(w, K)) == sorted(words(seq)) and len(w) == 2


def test_cds_segments_give_no_join_words():
    a, b = "ACGTTGCAAGGCTTAC", "GGATCCATTGCAGTCA"
    cs = X.CopySeq([a.encode(), b.encode()], [0, 100])
    w, idx, rep, g = cs.windows(K)
    assert set(core.decode_kmers(w, K)) == words(a) | words(b)
    assert len(w) == (len(a) - K + 1) + (len(b) - K + 1)
    assert set(g) == set(range(0, len(a) - K + 1)) | set(range(100, 100 + len(b) - K + 1))


def test_equal_ids_flagged_not_used(fx):
    _e, t = _run(fx)
    p = t["pairs"]
    eq = p[p.equal_native_id.str.startswith("yes")]
    assert set(zip(eq.copy_gar, eq.copy_mac)) >= {("Gar:A_g", "Mac:A_m"), ("Gar:B_g", "Mac:B_m")}
    assert (eq.equal_native_id == "yes {not used as evidence}").all()
    c = t["controls"].set_index("control").loc["ID_FLAG"]
    assert c.n == len(eq)


def test_ties_kept_and_family_partner(fx):
    _e, t = _run(fx)
    fm = _copy(t, "Mac:F_m")                   # F_m is identical to F1 and F2: two tied best partners
    assert fm.n_best_ties == 2 and set(fm.best_partner_jaccard.split(";")) == {"Gar:F1", "Gar:F2"}
    assert fm.best_jaccard == 1.0


def test_array_union_counts_each_copy_once(fx):
    _e, t = _run(fx)
    arr = t["arrays"].set_index("cluster_id")
    assert arr.loc["GA1", "n_words"] == len(words(fx["A"]) | words(fx["F"]))
    assert arr.loc["GA2", "n_words"] == len(words(fx["F"]) | words(fx["O"]))      # F1 and F2 both in GA2: F counted once
    ap = t["array_pairs"].set_index(["array_gar", "array_mac"])
    r = ap.loc[("GA1", "MA1")]
    assert r.n_shared == len(words(fx["A"]) | words(fx["F"])) and r.jaccard == 1.0
    assert r.n_gar_copies_with_best_partner_in_mac_array == 2 and r.share_gar_copies_with_best_partner_in_mac_array == 1.0
    assert r.catalogue_pair == "no"                       # found without a catalogue pair: discovery not restricted
    assert ap.loc[("GA2", "MA1"), "catalogue_pair"] == "yes {tag only}"
    assert r.equal_catalogue_label.startswith("yes")


def test_pos_control_and_neg1(fx):
    _e, t = _run(fx)
    c = t["controls"]
    pos = c[c.control == "POS+"].iloc[0]
    assert pos.n == 1 and pos.denominator == 1 and pos.result == "pass"
    neg = c[c.control == "NEG-1"].iloc[0]
    assert neg.denominator > 0


def test_coverage_hand_computed():
    a = "ACGTTGCAAGGCTTACGATCGGA"          # 23 bp
    b = a[5:18]                            # 13 bp shared stretch -> 3 shared words at k = 11
    ca, cb = X.pair_coverage(X.CopySeq([a.encode()], [0]), X.CopySeq([b.encode()], [0]), K)
    assert ca == pytest.approx(13 / 23) and cb == 1.0


def test_numbers_do_not_depend_on_shards_or_dense_switch(fx):
    _e1, t1 = _run(fx)
    _e2, t2 = _run(fx, n_shards=4, n_scan_groups=2, heavy_cells=0, dense_block=3)
    cols = ["copy_gar", "copy_mac", "n_shared", "jaccard", "n_shared_specific_bg_genome", "n_shared_family_panel", "n_shared_in_repeat",
            "occ_shared_gar", "occ_shared_mac"]
    a = t1["pairs"][cols].sort_values(["copy_gar", "copy_mac"]).reset_index(drop=True)
    b = t2["pairs"][cols].sort_values(["copy_gar", "copy_mac"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(t1["array_pairs"].reset_index(drop=True), t2["array_pairs"].reset_index(drop=True))


def test_dinucleotide_shuffle_keeps_composition():
    rng = np.random.default_rng(3)
    s = core.encode(rand(np.random.default_rng(5), 500) + "NN" + rand(np.random.default_rng(6), 300))
    t = X.dinucleotide_shuffle(s, rng)
    assert (X.dinucleotide_counts(s) == X.dinucleotide_counts(t)).all()
    assert (t[s > 3] == s[s > 3]).all() and t[0] == s[0] and t[-1] == s[-1] and not (t == s).all()
    t2 = X.dinucleotide_shuffle(s, np.random.default_rng(3))
    assert (t == t2).all()


def test_multiplicity_and_occurrences():
    rep = "ACGTTGCAAGGC"                        # 12 bp; tandem twice in the Gar copy
    gar = rep * 2
    src = X.DictSource({"C_gar_1": gar, "C_mac_1": rep})
    copies = pd.DataFrame([dict(copy_id="Gar:x", haplotype="Gar", native_id="x", contig="C_gar_1", start0=0, end=len(gar), strand="+", has_gene_model="yes"),
                           dict(copy_id="Mac:y", haplotype="Mac", native_id="y", contig="C_mac_1", start0=0, end=len(rep), strand="+", has_gene_model="no")])
    seqd = X.load_sequences(copies, None, src, bases=("gene_span",))
    seqs, labels, reasons = seqd["gene_span"]
    arrays = pd.DataFrame(columns=["cluster_id", "haplotype", "copy_id"])
    eng, _bg, _ = X.run_basis(copies, seqs, labels, reasons, arrays, K, background_source=src, hap_prefix=HAP, settings=settings(), log=lambda *_: None)
    t = X.build_tables(eng, "gene_span", settings=settings())
    r = t["pairs"].iloc[0]
    # Mac words: 2 (ACGTTGCAAGG, CGTTGCAAGGC); each occurs twice in the Gar copy (positions 0/12 and 1/13)
    assert r.n_shared == 2 and r.occ_shared_gar == 4 and r.occ_shared_mac == 2
    assert r.basis_gar == "gene_span" and r.basis_mac == "candidate_interval"
    assert r.n_shared_specific_bg_genome == 2            # all occurrences lie inside the two copies
    cg = t["copies"].set_index("copy_id").loc["Gar:x"]
    assert cg.max_multiplicity == 2 and cg.n_windows == len(gar) - K + 1


def test_cds_basis_reuses_the_gene_span_background(fx, tmp_path):
    c = fx["copies"]
    segs = []
    for cid in ("Gar:A_g", "Mac:A_m", "Gar:F1", "Mac:F_m", "Gar:O_g", "Mac:O_m"):
        r = c.set_index("copy_id").loc[cid]
        segs += [dict(copy_id=cid, contig=r.contig, start0=r.start0 + 5, end=r.start0 + 30), dict(copy_id=cid, contig=r.contig, start0=r.start0 + 32, end=r.end - 3)]
    segs = pd.DataFrame(segs)
    seqd = X.load_sequences(c, segs, fx["src"], bases=("gene_span", "cds"))
    st = settings(n_shards=2, n_scan_groups=2)
    cache = str(tmp_path / "bg")
    out = {}
    for basis, use_cache in (("gene_span", True), ("cds", True), ("cds", False)):
        seqs, labels, reasons = seqd[basis]
        eng, _bg, _ = X.run_basis(c, seqs, labels, reasons, fx["arrays"], K, background_source=fx["src"], hap_prefix=HAP, settings=st,
                                  log=lambda *_: None, bg_cache=cache if use_cache else None, bg_cache_key="fixture")
        out[(basis, use_cache)] = X.build_tables(eng, basis, settings=st)["pairs"].sort_values(["copy_gar", "copy_mac"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(out[("cds", True)], out[("cds", False)])
    cds = out[("cds", False)]
    assert (cds.basis_gar == "cds").all() and len(cds) >= 3
    t = X.build_tables(eng, "cds", settings=st)["copies"].set_index("copy_id")
    assert t.loc["Gar:B_g", "state"] == "NOT_TESTABLE" and t.loc["Gar:B_g", "state_reason"] == "no CDS segment in the segment table"


def test_background_counts_do_not_depend_on_chunk_or_threads(fx):
    words_all = np.unique(np.concatenate([core.kmers_of(fx["gs"], K)[0], core.kmers_of(fx["ms"], K)[0]]))
    unions = {s: words_all[X.shard_of(words_all, 2) == s] for s in (0, 1)}
    a, _ = X.background_counts(fx["src"], HAP, unions, K, bitset_bits=20, n_shards=2, chunk=10_000_000, threads=1)
    b, _ = X.background_counts(fx["src"], HAP, unions, K, bitset_bits=20, n_shards=2, chunk=37, threads=3)
    for h in HAP:
        for s in (0, 1):
            assert (a[h][s] == b[h][s]).all()
    # naive count of one word: the O sequence occurs once in Gar and twice in Mac
    w = core.kmers_of(fx["O"][:K], K)[0][0]
    s = int(X.shard_of(np.array([w], np.uint64), 2)[0])
    i = int(np.searchsorted(unions[s], w))
    assert a["Gar"][s][i] == 1 and a["Mac"][s][i] == 2


def test_spilled_windows_give_the_same_numbers(fx, tmp_path):
    seqd = X.load_sequences(fx["copies"], None, fx["src"], bases=("gene_span",))
    seqs, labels, reasons = seqd["gene_span"]
    st = settings(n_shards=4, n_scan_groups=2)
    out = []
    for spill in (None, str(tmp_path / "spill")):
        eng, _bg, _ = X.run_basis(fx["copies"], seqs, labels, reasons, fx["arrays"], K, background_source=fx["src"], hap_prefix=HAP, settings=st,
                                  log=lambda *_: None, spill_dir=spill)
        t = X.build_tables(eng, "gene_span", settings=st)
        out.append(t)
    pd.testing.assert_frame_equal(out[0]["pairs"], out[1]["pairs"])
    pd.testing.assert_frame_equal(out[0]["copies"], out[1]["copies"])
    pd.testing.assert_frame_equal(out[0]["array_pairs"], out[1]["array_pairs"])


def test_pair_sink_writes_the_same_table(fx, tmp_path):
    seqd = X.load_sequences(fx["copies"], None, fx["src"], bases=("gene_span",))
    seqs, labels, reasons = seqd["gene_span"]
    st = settings()
    eng, _bg, _ = X.run_basis(fx["copies"], seqs, labels, reasons, fx["arrays"], K, background_source=fx["src"], hap_prefix=HAP, settings=st, log=lambda *_: None)
    full = X.build_tables(eng, "gene_span", settings=st)["pairs"]
    path = str(tmp_path / "p.tsv.gz")
    sink = X.PairSink(path, lambda rule: "# maturity: [EXPERIMENTAL] x\n# size rule: " + rule + "\n")
    t = X.build_tables(eng, "gene_span", settings=st, pair_sink=sink)
    sink.close()
    assert t["pairs"] is None and sink.n == len(full)
    back = pd.read_csv(path, sep="\t", comment="#")
    assert list(back.columns) == list(full.columns) and len(back) == len(full)
    assert (back["n_shared"].to_numpy() == full["n_shared"].to_numpy()).all()
    assert open(path, "rb").read(2) == b"\x1f\x8b"
