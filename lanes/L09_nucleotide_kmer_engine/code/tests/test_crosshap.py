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


# ---------------------------------------------------------------------------------- check of r1 (17 Dec 2026): planted cases
def _mini(gar, mac, extra=(), arrays=(), labels=None, anchors=None, cat=None, background=True, **kw):
    """gar / mac: list of (copy name or None for a spacer / a sequence outside any copy, sequence). extra: further copies as
    (haplotype, name, name of the copy whose interval it has). arrays: (cluster_id, haplotype, copy name)."""
    rows, seqs = [], {}
    for hap, parts, contig in (("Gar", gar, "C_gar_1"), ("Mac", mac, "C_mac_1")):
        o, s = 0, ""
        for name, x in parts:
            if name:
                rows.append(dict(copy_id=f"{hap}:{name}", haplotype=hap, native_id=f"{hap}_{name}", contig=contig, start0=o, end=o + len(x),
                                 strand="+", has_gene_model="yes", role="cluster_member"))
            s += x
            o += len(x)
        seqs[contig] = s
    at = {r["copy_id"]: r for r in rows}
    rows += [dict(at[f"{h}:{of}"], copy_id=f"{h}:{n}", native_id=f"{h}_{n}") for h, n, of in extra]
    copies, src = pd.DataFrame(rows), X.DictSource(seqs)
    arr = pd.DataFrame([(a, h, f"{h}:{c}") for a, h, c in arrays], columns=["cluster_id", "haplotype", "copy_id"])
    seqd = X.load_sequences(copies, None, src, bases=("gene_span",))["gene_span"]
    st = settings(**kw)
    eng, _bg, _ = X.run_basis(copies, *seqd, arr, K, background_source=src if background else None, hap_prefix=HAP, settings=st, log=lambda *_: None)
    an = None if anchors is None else pd.DataFrame([dict(pair_id=p, scope="flank", copy_gar=f"Gar:{g}", copy_mac=f"Mac:{m}") for p, g, m in anchors])
    ct = None if cat is None else pd.DataFrame(cat, columns=["cluster_a", "cluster_b"])
    return eng, X.build_tables(eng, "gene_span", catalogue_pairs=ct, cluster_label=labels, anchor_pairs=an, settings=st)


@pytest.fixture()
def S():
    rng = np.random.default_rng(11)
    return lambda n: rand(rng, n)


def test_family_needs_two_genomic_positions(S):
    a = S(40)                                    # two Gar copy ids on one interval: one position, not a family word
    _e, t = _mini([("x", a), (None, S(20))], [("y", a), (None, S(20))], extra=[("Gar", "x2", "x")])
    r = _pair(t, "Gar:x", "Mac:y")
    assert r.n_shared_family_panel == 0 and r.n_shared_specific_bg_genome == r.n_shared == 30


def test_word_at_the_count_cap_is_never_specific(S):
    w, g = S(K), [S(9) for _ in range(5)]        # 3 times in the Gar copy, once more outside; the count saturates at cap = 3
    gar = w + g[0] + w + g[1] + w
    both = dict(gar=[("x", gar), (None, g[2] + w + g[3])], mac=[("y", w), (None, g[4])])
    r = _pair(_mini(**both, count_cap=3)[1], "Gar:x", "Mac:y")
    assert r.n_shared == 1 and r.n_shared_specific_bg_genome == 0 and r.n_shared_other_bg_genome == 1
    alone = dict(gar=[("x", gar), (None, g[2] + g[3])], mac=both["mac"])          # without the outside occurrence, cap not reached
    assert _pair(_mini(**alone, count_cap=255)[1], "Gar:x", "Mac:y").n_shared_specific_bg_genome == 1


def test_specific_needs_both_haplotypes(fx):
    _e, t = _run(fx)                             # O: once on Gar (inside the copy), twice on Mac (once outside any copy)
    n = len(words(fx["O"]))
    o = _copy(t, "Gar:O_g")
    assert o.n_words_specific_shared_bg_genome == 0 and o.n_words_other_shared_bg_genome == n
    r = t["array_pairs"].set_index(["array_gar", "array_mac"]).loc[("GA2", "MA2")]
    assert r.n_shared_specific_bg_genome == 0 and r.n_shared_other_bg_genome == n


def test_repeat_flag_on_any_base_of_the_window():
    s = list("ACGTTGCAAGGCTTACGATCGGATTCCAGT")
    s[15] = s[15].lower()                        # one soft-masked base: the 11 windows that hold it, wherever it lies in them
    w, idx, rep, g = X.CopySeq(["".join(s).encode()], [0]).windows(K)
    assert set(idx[rep]) == set(range(5, 16)) and len(idx) == 20


def test_ties_are_kept_on_both_sides(S):
    J, br, bc = X.best_sets(np.array([[5, 5, 1], [0, 2, 0]]), np.array([10, 10]), np.array([10, 10, 10]), np.ones(2, bool), np.ones(3, bool))
    assert [b.tolist() for b in br] == [[0, 1], [1]] and [b.tolist() for b in bc] == [[0], [0], [0]]
    a = S(40)
    _e, t = _mini([("x", a), (None, S(20))], [("y1", a), (None, S(20)), ("y2", a), (None, S(20))])
    c = _copy(t, "Gar:x")
    assert c.n_best_ties == 2 and c.best_partner_jaccard == "Mac:y1;Mac:y2"
    assert c.n_best_ties_nonrepeat == 2 and c.best_partner_nonrepeat == "Mac:y1;Mac:y2" and c.best_is_reciprocal_nonrepeat == "yes"
    p = t["pairs"]
    assert (p.mac_is_best_of_gar_nonrepeat == "yes").all() and (p.reciprocal_best_nonrepeat == "yes").all()
    assert (p.best_tie_nonrepeat == "yes {2 Mac units tied for the Gar unit}").all()


def test_containment_direction(S):
    a = S(60)                                    # Gar 50 words, Mac = its first 25 bp = 15 words, all shared
    r = _pair(_mini([("x", a), (None, S(20))], [("y", a[:25]), (None, S(20))])[1], "Gar:x", "Mac:y")
    assert (r.n_words_gar, r.n_words_mac, r.n_shared) == (50, 15, 15)
    assert r.containment_gar_in_mac == pytest.approx(15 / 50) and r.containment_mac_in_gar == 1.0


def test_pos_control_fails_with_one_miss(S):
    a, b = S(40), S(40)
    g, m = [("a", a), (None, S(20)), ("b", b), (None, S(20))], [("a", a), (None, S(20)), ("b", b), (None, S(20)), ("z", S(40))]
    get = lambda anc: _mini(g, m, anchors=anc)[1]["controls"].set_index("scope").loc["anchor_flank"]
    ok, miss = get([("p1", "a", "a"), ("p2", "b", "b")]), get([("p1", "a", "a"), ("p2", "b", "z")])
    assert (ok.n, ok.denominator, ok.result) == (2, 2, "pass") and (miss.n, miss.denominator, miss.result) == (1, 2, "fail")


def test_copy_of_exactly_k_bases_is_testable(S):
    w = S(K)
    _e, t = _mini([("x", w), (None, S(20)), ("s", w[:K - 1]), (None, S(20))], [("y", w), (None, S(20))])
    assert _copy(t, "Gar:x").state == "SHARED_WORDS_FOUND" and _copy(t, "Gar:x").n_words == 1
    assert _copy(t, "Gar:s").state == "NOT_TESTABLE"


def _repeat_case(S):
    """Gar x = long repeat + short unique part. Mac r holds the repeat, Mac u the unique part; the repeat is soft-masked on
    both haplotypes and lies once more in the Mac genome. Gar q is repeat only, Gar n shares nothing."""
    R, U = S(80).lower(), S(30)
    return R, U, _mini([("x", R + U), (None, S(20)), ("q", R[:40]), (None, S(20)), ("n", S(40)), (None, S(20))],
                       [("r", R), (None, S(20)), ("u", U), (None, S(20) + R)],
                       arrays=[("GA", "Gar", "x"), ("GQ", "Gar", "q"), ("MA", "Mac", "r"), ("MA", "Mac", "u"), ("MU", "Mac", "u")])


def test_best_partner_on_all_nonrepeat_and_specific_words(S):
    _R, U, (_e, t) = _repeat_case(S)
    r, u = _pair(t, "Gar:x", "Mac:r"), _pair(t, "Gar:x", "Mac:u")
    assert r.mac_is_best_of_gar == "yes" and u.mac_is_best_of_gar == "no"                       # all words: the repeat decides
    assert u.mac_is_best_of_gar_nonrepeat == "yes" and u.reciprocal_best_nonrepeat == "yes" and u.state_nonrepeat == "SHARED_WORDS_FOUND"
    n_own = _copy(t, "Gar:x").n_words_nonrepeat
    assert n_own == 20 and u.jaccard_nonrepeat == 1.0                                          # words of U only (the junction words hold repeat)
    assert u.mac_is_best_of_gar_specific == "yes" and u.reciprocal_best_specific == "yes" and u.n_shared_specific_bg_genome == 20
    assert pd.isna(r.mac_is_best_of_gar_nonrepeat) and pd.isna(r.jaccard_nonrepeat)             # Mac r has no non-repeat word: missing, not "no"
    assert r.state_nonrepeat == "NOT_TESTABLE {no word outside soft-masked repeat in the Mac unit}"
    x = _copy(t, "Gar:x")
    assert x.best_partner_jaccard == "Mac:r" and x.best_partner_nonrepeat == "Mac:u" and x.best_is_reciprocal_specific == "yes"


def test_copy_without_nonrepeat_words_has_a_state_not_a_best(S):
    _R, _U, (_e, t) = _repeat_case(S)
    q, n = _copy(t, "Gar:q"), _copy(t, "Gar:n")
    assert q.state == "SHARED_WORDS_FOUND" and q.state_nonrepeat == "NOT_TESTABLE" and "no word outside soft-masked repeat" in q.state_reason_nonrepeat
    assert pd.isna(q.best_partner_nonrepeat) and pd.isna(q.n_best_ties_nonrepeat) and pd.isna(q.best_is_reciprocal_nonrepeat)
    assert q.state_specific == "NOT_TESTABLE" and "no specific word" in q.state_reason_specific      # every word of q is also in Gar x
    assert _pair(t, "Gar:q", "Mac:r").state_specific == "NOT_TESTABLE {no specific word in either unit}"
    assert n.state_nonrepeat == "NOT_FOUND" and n.best_partner_nonrepeat.startswith("none") and "found" in n.state_reason_nonrepeat
    a = t["arrays"].set_index("cluster_id")
    assert a.loc["GQ", "state_nonrepeat"] == "NOT_TESTABLE" and a.loc["GA", "best_array_nonrepeat"] == "MA;MU"      # tie: only U counts


def test_array_words_in_repeat_are_left_out_of_the_nonrepeat_count(S):
    _R, U, (_e, t) = _repeat_case(S)
    r = t["array_pairs"].set_index(["array_gar", "array_mac"]).loc[("GA", "MA")]
    assert r.n_shared == 70 + 20 and r.n_shared_in_repeat == 70                                 # 80 bp repeat, 30 bp unique part
    assert r.jaccard_nonrepeat == 1.0 and r.state_nonrepeat == "SHARED_WORDS_FOUND"


def test_untestable_array_pair_is_missing_not_zero(S):
    a = S(40)
    _e, t = _mini([("x", a), (None, S(20)), ("s", "ACGT"), (None, S(20)), ("n", S(40))], [("y", a), (None, S(20)), ("z", S(40))],
                  arrays=[("GA", "Gar", "x"), ("GS", "Gar", "s"), ("GN", "Gar", "n"), ("MA", "Mac", "y"), ("MZ", "Mac", "z")],
                  cat=[("GS", "MA"), ("GN", "MZ"), ("GA", "MA")])
    ap = t["array_pairs"].set_index(["array_gar", "array_mac"])
    r = ap.loc[("GS", "MA")]
    assert r.state == "NOT_TESTABLE" and r.state_reason == "no member copy of the Gar array is testable in this basis"
    for c in ap.columns[list(ap.columns).index("n_shared"):]:
        if c not in ("catalogue_pair", "equal_catalogue_label", "array_membership_basis") and not c.startswith("state"):
            assert pd.isna(r[c]), c
    assert pd.isna(r.n_words_gar) and r.n_words_mac == 30 and r.state_nonrepeat.startswith("NOT_TESTABLE")
    f = ap.loc[("GN", "MZ")]
    assert f.state == "NOT_FOUND" and f.n_shared == 0 and f.jaccard == 0 and "no shared word found" in f.state_reason
    assert ap.loc[("GA", "MA"), "n_shared"] == 30
    J, _b, _c = X.best_sets(np.array([[3], [0]]), np.array([5, 0]), np.array([5]), np.array([True, False]), np.array([True]))
    assert J[0, 0] == 3 / 7 and np.isnan(J[1, 0])
    for n in ("arrays", "array_pairs"):
        assert (t[n].array_membership_basis == "label_seeded [METHOD NOT YET CORRECT]").all()


def test_neg1_uses_only_clean_pairs(S):
    lab = {"A-G1": "A", "B-G1": "B", "C-G1": "C", "GFC012-G01": "GFC012", "A-M1": "A", "B-M1": "B", "C-M1": "C", "D-M1": "D"}
    memb = pd.DataFrame([("A-G1", "c1"), ("B-G1", "c2"), ("B-G1", "c1"), ("C-G1", "c3"), ("GFC012-G01", "c4"), ("A-M1", "m1"), ("B-M1", "m2"), ("C-M1", "m3"),
                         ("D-M1", "m4"), ("GFC012-M01", "m4")], columns=["cluster_id", "copy_id"])
    lab["GFC012-M01"] = "GFC012"
    ga, ma = ["A-G1", "B-G1", "C-G1", "GFC012-G01"], ["A-M1", "B-M1", "C-M1", "D-M1"]
    c = X.neg1_pair_classes(ga, ma, lab, X.carried_labels(memb, lab))
    at = lambda n: {(ga[i], ma[j]) for i, j in zip(*np.nonzero(c[n]))}
    assert at("same") == {("A-G1", "A-M1"), ("B-G1", "B-M1"), ("C-G1", "C-M1")}
    assert at("mixed") == {("B-G1", "A-M1"), ("A-G1", "B-M1")}                                   # copy c1 carries the labels A and B
    assert at("clean") == {("A-G1", "C-M1"), ("B-G1", "C-M1"), ("C-G1", "A-M1"), ("C-G1", "B-M1")}
    assert at("held") == {(g, m) for g in ga for m in ma if g.startswith("GFC012") or m == "D-M1"}  # D-M1 holds a held-out copy


def test_neg1_rule_counts_unrelated_reciprocal_best_arrays(S):
    a, b = S(40), S(40)
    g, m = [("a", a), (None, S(20)), ("b", b), (None, S(20))], [("a", a), (None, S(20)), ("b", b), (None, S(20))]
    arr = [("A-G1", "Gar", "a"), ("B-G1", "Gar", "b"), ("A-M1", "Mac", "a"), ("B-M1", "Mac", "b")]
    get = lambda lab: _mini(g, m, arrays=arr, labels=lab)[1]["controls"].set_index("scope")
    ok = get({"A-G1": "A", "A-M1": "A", "B-G1": "B", "B-M1": "B"})
    bad = get({"A-G1": "A", "A-M1": "A", "B-G1": "B", "B-M1": "C"})
    r0, r1 = ok.loc["reciprocal_best_arrays_other_family"], bad.loc["reciprocal_best_arrays_other_family"]
    assert (r0.n, r0.denominator, r0.result) == (0, 2, "pass") and (r1.n, r1.denominator, r1.result) == (1, 2, "fail")
    assert ok.loc["array_pairs_other_family", "n"] == 0 and ok.loc["array_pairs_other_family", "denominator"] == 2
    assert bad.loc["array_pairs_other_family", "n"] == 1 and bad.loc["array_pairs_other_family", "denominator"] == 3
    assert X.CONTROL_RULES == dict(neg1_max_false_link_share=0.05, neg2_max_chance_share=0.05)


def test_neg2_rule():
    d = dict(n_pairs_testable=1000, shared_words_total=9, shared_q99=1, shared_max=1, best_jaccard_per_copy_q50=0., best_jaccard_per_copy_q99=0., best_jaccard_per_copy_max=0.)
    rows = [dict(k=17, basis_family="cds", shuffled=dict(d, n_pairs_with_shared_word=n), real=dict(n_pairs_with_shared_word=100)) for n in (5, 6)]
    t = X.neg2_table(rows, 1)
    assert t.result.tolist() == ["pass", "fail"] and t.value.tolist() == [0.05, 0.06]


def test_k_sensitivity_names_the_state_of_each_k(tmp_path):
    cols = ["array_gar", "array_mac", "catalogue_pair", "jaccard", "n_shared", "n_shared_specific_bg_genome", "reciprocal_best_array",
            "reciprocal_best_array_nonrepeat", "reciprocal_best_array_specific", "state", "state_reason"]
    ok = [0.5, 9, 3, "yes", "yes", "no", "SHARED_WORDS_FOUND", ""]
    tab = {11: [["G1", "M1", "no", *ok], ["G2", "M1", "no", *ok]], 21: [["G1", "M2", "yes {tag only}", *ok]]}
    state = {11: dict(G1="x", G2="x", M1="x", M2="x"), 21: dict(G1="x", G2="NOT_TESTABLE", M1="x", M2="x")}
    for k in tab:
        X.write_table(pd.DataFrame(tab[k], columns=cols), str(tmp_path / f"CROSSHAP_array_pairs_cds_k{k}.tsv.gz"), "# h\n")
        X.write_table(pd.DataFrame(state[k].items(), columns=["cluster_id", "state"]), str(tmp_path / f"CROSSHAP_arrays_cds_k{k}.tsv.gz"), "# h\n")
    t = X.k_sensitivity(str(tmp_path), (11, 21), ("cds",)).set_index(["array_gar", "array_mac"])
    nf, nt = t.loc[("G1", "M1")], t.loc[("G2", "M1")]
    assert nf.state_k21 == "NOT_FOUND" and nf.n_shared_k21 == "0" and nf.reciprocal_best_array_k21 == "no" and "found" in nf.state_reason_k21
    assert nt.state_k21 == "NOT_TESTABLE" and pd.isna(nt.n_shared_k21) and pd.isna(nt.jaccard_k21) and pd.isna(nt.reciprocal_best_array_k21)
    assert nt.n_shared_k11 == "9" and t.loc[("G1", "M2"), "state_k11"] == "NOT_FOUND"
    assert (t.array_membership_basis == X.ARRAY_MEMBERSHIP).all() and not t.astype(str).apply(lambda c: c.str.contains("absent")).any().any()


def _write_inputs(fx, d):
    """Input folder + indexed FASTA of the module fixture."""
    inp = d / "inputs"
    inp.mkdir()
    with open(d / "ref.fa", "wb") as fh, open(d / "ref.fa.fai", "wb") as fi:
        for c, s in (("C_gar_1", fx["gs"]), ("C_mac_1", fx["ms"])):
            fh.write(f">{c}\n".encode())
            fi.write(f"{c}\t{len(s)}\t{fh.tell()}\t{len(s)}\t{len(s) + 1}\n".encode())
            fh.write(s.encode() + b"\n")
    c = fx["copies"].assign(clusters="", source="fixture")
    segs = [dict(copy_id=r.copy_id, contig=r.contig, start0=r.start0, end=r.end) for r in c.itertuples() if r.copy_id[4:] in ("A_g", "A_m", "F1", "F_m", "B_g")]
    lab = pd.DataFrame([("GA1", "FAM1"), ("GA2", "FAM2"), ("MA1", "FAM1"), ("MA2", "FAM2"), ("MA3", "FAM3")], columns=["cluster_id", "catalogue_label"])
    tabs = dict(copies=c, cds_segments=pd.DataFrame(segs), clusters=fx["arrays"], cluster_labels=lab,
                catalogue_pairs=pd.DataFrame([("GA2", "MA1"), ("GA2", "MA3")], columns=["cluster_a", "cluster_b"]),
                anchor_pairs=pd.DataFrame(dict(pair_id=["anc1"], scope=["flank"], copy_gar=["Gar:A_g"], copy_mac=["Mac:A_m"])),
                INPUTS_md5=pd.DataFrame([("reference", "ref.fa", 1, "x")], columns=["role", "path", "bytes", "md5"]))
    for n, t in tabs.items():
        t.to_csv(inp / f"{n}.tsv", sep="\t", index=False, lineterminator="\n")
    return str(inp), str(d / "ref.fa")


def _body(path):
    op = X.gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as fh:
        return [x for x in fh if not x.startswith("#")]


def test_derived_run_equals_the_full_run(fx, tmp_path, monkeypatch):
    import json
    import shutil
    inp, ref = _write_inputs(fx, tmp_path)
    full, old, new = str(tmp_path / "full"), str(tmp_path / "old"), str(tmp_path / "new")
    monkeypatch.setattr(X, "code_state", lambda: dict(commit="c1", tree="clean", n_changed_files=0))
    kw = dict(ks=(11, 15), bases=("cds", "gene_span"), settings=settings(), log=lambda *_: None)
    X.run_all(inp, ref, full, **kw)
    # a source run in the r1 layout: without the new columns, 0 in the untestable array pairs
    shutil.copytree(full, old)
    shutil.copytree(inp, os.path.join(old, "inputs"))
    for f in sorted(os.listdir(old)):
        if f.startswith("CROSSHAP_") and f.endswith(".tsv.gz") and "sensitivity" not in f:
            p = os.path.join(old, f)
            t = pd.read_csv(p, sep="\t", comment="#", dtype=str, keep_default_na=False)
            drop = [c for c in t.columns if c.endswith(("_nonrepeat", "_specific")) and c not in (
                "best_partner_specific", "best_array_specific", "n_partner_copies_nonrepeat", "n_partner_copies_specific")]
            t = t.drop(columns=drop + (["array_membership_basis"] if "array_membership_basis" in t else []))
            if "array_pairs" in f:
                bad = t.state == "NOT_TESTABLE"
                flags = [c for c in t.columns if "best_array" in c]
                assert bad.any() == ("cds" in f)
                for c in t.columns[list(t.columns).index("n_words_gar"):]:
                    if c not in ("catalogue_pair", "equal_catalogue_label", "state", "state_reason"):
                        t.loc[bad & (t[c] == "NA"), c] = "no" if c in flags else "0"
                t = t.drop(columns=["state_reason"])
            with X.gzip.open(p, "rt", encoding="utf-8") as fh:
                head = "".join(x for x in fh if x.startswith("#"))
            X.write_table(t, p, head)
    X.derive_all(old, new, source_note="fixture", **kw)
    names = [os.path.relpath(os.path.join(r, f), full) for r, _d, fs in os.walk(full) for f in fs if f.endswith((".tsv", ".tsv.gz"))]
    assert len(names) > 40
    for f in names:
        assert _body(os.path.join(full, f)) == _body(os.path.join(new, f)), f
    prov = X._read_prov(os.path.join(new, "CROSSHAP_copies_cds_k11.tsv.gz"))
    assert prov["code"] == dict(commit="c1", tree="clean", n_changed_files=0, allow_dirty_flag=False)
    assert prov["derived_from"]["run"] == "old" and prov["derived_from"]["note"] == "fixture" and len(prov["derived_from"]["md5"]) == 4
    # parts written by another commit are not mixed into a run
    monkeypatch.setattr(X, "code_state", lambda: dict(commit="c2", tree="clean", n_changed_files=0))
    with pytest.raises(RuntimeError, match="finished earlier by code commit c1"):
        X.derive_all(old, new, **kw)
    with pytest.raises(RuntimeError, match="finished earlier by code commit c1"):
        X.run_all(inp, ref, full, **kw)
    # a source table that lost a pair row is refused
    d = json.load(open(os.path.join(old, "DONE_cds_k11.json")))
    d["n_pairs_with_shared_word"] += 1
    json.dump(d, open(os.path.join(old, "DONE_cds_k11.json"), "w"))
    with pytest.raises(RuntimeError, match="a full run is needed"):
        X.derive_all(old, str(tmp_path / "new2"), **kw)


def test_run_from_a_dirty_tree_is_refused(fx, tmp_path, monkeypatch):
    inp, ref = _write_inputs(fx, tmp_path)
    kw = dict(ks=(11,), bases=("gene_span",), settings=settings(), log=lambda *_: None)
    for tree in ("dirty", "unknown"):
        monkeypatch.setattr(X, "code_state", lambda: dict(commit="c1", tree=tree, n_changed_files=2))
        with pytest.raises(RuntimeError, match="--allow-dirty"):
            X.run_all(inp, ref, str(tmp_path / "o1"), **kw)
        with pytest.raises(RuntimeError, match="--allow-dirty"):
            X.derive_all(str(tmp_path), str(tmp_path / "o1"), **kw)
    assert not (tmp_path / "o1").exists()
    X.run_all(inp, ref, str(tmp_path / "o2"), allow_dirty=True, **kw)
    for f in os.listdir(tmp_path / "o2"):
        if ".tsv" in f:
            c = X._read_prov(str(tmp_path / "o2" / f))["code"]
            assert c["commit"] == "c1" and c["tree"] == "unknown" and c["allow_dirty_flag"] is True, f


def test_code_state_reads_git():
    st = X.code_state()
    assert st["tree"] in ("clean", "dirty", "unknown") and (st["tree"] == "unknown" or len(st["commit"]) == 40)
