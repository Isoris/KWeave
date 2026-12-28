"""measure word-catalogue (28 Dec 2026): planted genes with known answers, and every count and level against plain string code."""
import collections
import gzip
import json
import os
import random
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from kweave_measure import cli as MC, wordcatalogue as W  # noqa: E402

K = 15
rc = lambda s: s[::-1].translate(str.maketrans("ACGT", "TGCA"))
can = lambda s: min(s, rc(s))


def R(p):
    return pd.read_csv(p, sep="\t", comment="#", keep_default_na=False, na_values=[""])


def world(tmp, seed=5, nested=False):
    """two genomes A, B. Family F1: a1, a2 (identical but one base in the last exon) and a3 (reverse strand, 8 % changed) in one cluster of A, b1 (3 % changed) in B, group g1 = a1, b1.
    `solo` in A and B (one base in 100 differs). `near` cuts the upstream of a2. `ctx` in A: member of F1 outside the cluster, no set. `nc` (GFF only) carries a junction of a1.
    nested: `host` (listed, no set) lies over `solo` of A on the other strand; `twin` (reported) lies over `solo` of B."""
    rnd = random.Random(seed)
    dna = lambda n: "".join(rnd.choice("ACGT") for _ in range(n))
    mut = lambda s, p: "".join(rnd.choice([x for x in "ACGT" if x != b]) if rnd.random() < p else b for b in s)
    ex = [(0, 60), (130, 170), (240, 300), (380, 470)]                    # exons of the model inside a gene of 500
    gene = dna(500)
    a2 = gene[:400] + ("A" if gene[400] != "A" else "C") + gene[401:]
    solo = dna(500)
    G, gff, rows = {}, {}, []

    def build(h, parts):
        s, g, x = "", [], 0
        for name, seq, strand, exons, group in parts:
            if name is None:
                s += seq
                continue
            a, n = len(s), len(seq)
            s += seq if strand == "+" else rc(seq)
            e = [(a + p, a + q) if strand == "+" else (a + n - q, a + n - p) for p, q in exons]
            g.append((name, a, a + n, strand, sorted(e)))
            if group is not None:
                rows.append(dict(genome=h, gene=name, **group))
        G[h] = s
        gff[h] = g
    row = lambda set_, g1, cl, f: dict(set=set_, group=g1, cluster=cl, family=f)
    junction_copy = dna(80) + gene[30:60] + dna(50) + gene[130:165] + dna(80)
    build("A", [(None, dna(300), 0, 0, 0), ("a1", gene, "+", ex, row("cluster", "g1", "C1", "F1")), (None, dna(150), 0, 0, 0), ("near", dna(120), "+", [(0, 120)], row("", "", "", "")),
                (None, dna(40), 0, 0, 0), ("a2", a2, "+", ex, row("cluster", "g2", "C1", "F1")), (None, dna(260), 0, 0, 0), ("a3", mut(gene, .08), "-", ex, row("cluster", "g3", "C1", "F1")),
                (None, dna(300), 0, 0, 0), ("solo", solo, "+", ex, row("single", "s", "", "S")), (None, dna(200), 0, 0, 0), ("ctx", mut(gene, .05), "+", ex, row("", "g1", "", "F1")),
                (None, dna(200) + "N" * 20 + dna(50), 0, 0, 0), ("nc", junction_copy, "+", [(80, 110), (160, 195)], None), (None, dna(100), 0, 0, 0)])
    build("B", [(None, dna(200), 0, 0, 0), ("b1", mut(gene, .03), "+", ex, row("cluster", "g1", "C2", "F1")), (None, dna(200), 0, 0, 0), ("solo", mut(solo, .01), "-", ex, row("single", "s", "", "S")),
                (None, dna(120) + rc(gene[380:425]) + dna(120), 0, 0, 0)])
    if nested:
        s = {h: next(g for g in gff[h] if g[0] == "solo") for h in "AB"}
        gff["A"].append(("host", s["A"][1] - 60, s["A"][2] + 40, "-", [(s["A"][1] - 60, s["A"][1] - 20), (s["A"][2], s["A"][2] + 40)]))
        gff["B"].append(("twin", s["B"][1], s["B"][2], "+", [(s["B"][1], s["B"][1] + 200), (s["B"][1] + 300, s["B"][2])]))
        rows += [dict(genome="A", gene="host", **row("", "h", "", "H")), dict(genome="B", gene="twin", **row("single", "t", "", "T"))]
    t = pd.DataFrame(rows)
    a = ["--genes", str(tmp / "genes.tsv"), "--levels", "group,cluster,family", "-k", str(K), "--upstream", "100", "--threads", "2"]
    t.to_csv(tmp / "genes.tsv", sep="\t", index=False)
    for h in "AB":
        with open(tmp / f"{h}.fa", "w", newline="\n") as f:
            s = G[h]
            f.write(f">{h}_1\n" + "\n".join(s[i:i + 70] for i in range(0, len(s), 70)) + "\n")
        (tmp / f"{h}.fa.fai").write_text(f"{h}_1\t{len(s)}\t{len(h) + 4}\t70\t71\n")
        with open(tmp / f"{h}.gff3", "w", newline="\n") as f:
            f.write("##gff-version 3\n")
            for name, b, e, st, exs in gff[h]:
                f.write(f"{h}_1\t.\tgene\t{b + 1}\t{e}\t.\t{st}\t.\tID={name}\n{h}_1\t.\tmRNA\t{b + 1}\t{e}\t.\t{st}\t.\tID=t-{name};Parent={name}\n")
                for i, (x, y) in enumerate(exs):
                    f.write(f"{h}_1\t.\texon\t{x + 1}\t{y}\t.\t{st}\t.\tID=e-{name}-{i};Parent=t-{name}\n")
                    if name != "nc":
                        x2, y2 = (x + 20 if i == 0 and st == "+" else x), (y - 20 if i == len(exs) - 1 and st == "-" else y)
                        f.write(f"{h}_1\t.\tCDS\t{x2 + 1}\t{y2}\t.\t{st}\t0\tID=c-{name};Parent=t-{name}\n")
        a += ["--genome", f"{h}={tmp / h}.fa", "--gff", f"{h}={tmp / h}.gff3"]
    return a, G, gff, t


def brute(G, gff, t, other=True):
    """(copy, start) -> (word, level, place), and junction rows, by plain strings"""
    occ = collections.defaultdict(list)
    for h, s in G.items():
        for i in range(len(s) - K + 1):
            w = s[i:i + K]
            if "N" not in w:
                occ[can(w)].append((h, i))
    info = {(r.genome, r.gene): r for r in t.itertuples()}
    genes = {(h, g[0]): g for h in gff for g in gff[h]}
    span = {}
    for k in info:
        _n, a, b, st, _e = genes[k]
        oth = [g for (h, n), g in genes.items() if h == k[0] and n != k[1] and (other or (h, n) in info)]
        if st == "+":
            span[k] = (max([a - 100, 0] + [min(g[2], a) for g in oth if g[1] < a and g[2] > a - 100]), b)
        else:
            span[k] = (a, min([b + 100, len(G[k[0]])] + [max(g[1], b) for g in oth if g[2] > b and g[1] < b + 100]))
    lab = [lambda k: k] + [(lambda c: lambda k: (getattr(info[k], c) or k) if k in info else k)(c) for c in ("group", "cluster", "family")]
    out = {}
    for k, (lo, hi) in span.items():
        _n, a, b, st, ex = genes[k]
        plus = st == "+"
        cds = [(x + 20 if i == 0 and plus else x, y - 20 if i == len(ex) - 1 and not plus else y) for i, (x, y) in enumerate(ex)]
        for i in range(lo, hi - K + 1):
            w = G[k[0]][i:i + K]
            if "N" in w:
                continue
            w = can(w)
            hit = [[q for q in span if q[0] == h and span[q][0] <= p and p + K <= span[q][1]] for h, p in occ[w]]
            lev = 4
            for j in (3, 2, 1, 0):
                ok = all(any(lab[j](q) == lab[j](k) for q in x) for x in hit)
                if j == 0:
                    ok = ok and all(q == k or not info[q].set for x in hit for q in x)            # only a reported gene can take `one copy` away
                lev = j if ok else lev
            ty = "".join("U" if not a <= x < b else "E" if any(p <= x < q for p, q in ex) else "I" if ex[0][0] <= x < ex[-1][1] else "o" for x in range(i, i + K))
            run = "".join(c for n, c in enumerate(ty) if n == 0 or ty[n - 1] != c)
            place = "upstream" if "U" in ty else W.FEATURES[7] if "o" in ty else \
                {"E": "CDS" if any(p < i + K and q > i for p, q in cds) else "UTR", "I": "intron", "EI": "donor" if plus else "acceptor", "IE": "acceptor" if plus else "donor"}.get(run, "donor and acceptor")
            out[(k, i)] = (w, lev, place)
    J = collections.defaultdict(set)
    rows = []
    for (h, n), g in genes.items():
        if not other and (h, n) not in info:
            continue
        s, ends = "".join(G[h][x:y] for x, y in g[4]), np.cumsum([y - x for x, y in g[4]])
        for i in range(len(s) - K + 1):
            if any(i < e < i + K for e in ends[:-1]):
                J[can(s[i:i + K])].add((h, n))
                rows.append(((h, n), i, can(s[i:i + K])))
    jr = []
    for k, i, w in rows:
        if k in info and info[k].set:
            lev = 4
            if w not in occ:
                for j in (3, 2, 1, 0):
                    lev = j if all(lab[j](q) == lab[j](k) for q in J[w]) else lev
            jr.append((k, w, lev))
    return occ, out, jr


NAMES = ["one copy", "one group", "one cluster", "one family", "not specific"]


@pytest.mark.parametrize("other,nested", [("all", False), ("listed", False), ("all", True), ("listed", True)])
def test_every_word_against_plain_strings(tmp_path, other, nested):
    a, G, gff, t = world(tmp_path, nested=nested)
    MC.main(["word-catalogue", *a, "--other-genes", other, "--write-words", "--map", "family=F1", "--out", str(tmp_path / "o")])
    occ, out, jr = brute(G, gff, t, other == "all")
    setof = {(r.genome, r.gene): r.set for r in t.itertuples()}
    S = R(tmp_path / "o" / "WORDS_BY_PLACE.tsv").set_index(["set", "place", "level"])
    best = {}
    for (k, _i), (w, l, _p) in out.items():
        best[w] = min(l, best.get(w, 9))
    for s in ("cluster", "single"):
        for place, codes in W.GROUPS:
            ws = {w for (k, _i), (w, _l, p) in out.items() if setof[k] == s and p in [W.FEATURES[c] for c in codes]}
            for j, n in enumerate(NAMES):
                r = S.loc[(s, place, n)]
                q = {w for w in ws if best[w] == j}
                assert r.different_words == len(q), (s, place, n)
                assert r.only_in_A == sum({h for h, _p in occ[w]} == {"A"} for w in q) and r.in_several_genomes == sum(len({h for h, _p in occ[w]}) == 2 for w in q)
        jb = {}
        for k, w, l in jr:
            jb[w] = min(l, jb.get(w, 9))
        for j, n in enumerate(NAMES):
            assert S.loc[(s, "junction", n)].different_words == len({w for k, w, _l in jr if setof[k] == s and jb[w] == j}), (s, n)
    C = R(tmp_path / "o" / "COPIES.tsv").set_index("copy_id")
    assert set(C.index) == {f"{h}:{g}" for (h, g), s in setof.items() if s}
    for k, s in setof.items():
        if s:
            r = C.loc[f"{k[0]}:{k[1]}"]
            v = [(p, l) for (q, _i), (_w, l, p) in out.items() if q == k]
            for name, ps in (("CDS", ["CDS"]), ("UTR", ["UTR"]), ("splice_sites", ["donor", "acceptor", "donor and acceptor"]), ("intron", ["intron"]), ("upstream", ["upstream"])):
                assert r[f"words_{name}"] == sum(p in ps for p, _l in v) and r[f"copy_specific_{name}"] == sum(p in ps and l == 0 for p, l in v), (k, name)
            assert r.copy_specific_junction == sum(q == k and l == 0 for q, _w, l in jr) and r.words_all == len(v)
    M = R(tmp_path / "o" / "MAP.tsv")
    lev = {(r.copy_id, i): r.level for r in M.itertuples() for i in range(r.from0, r.to0)}
    F1 = {(r.genome, r.gene) for r in t.itertuples() if r.family == "F1"}
    want = {(f"{k[0]}:{k[1]}", i): NAMES[l] for (k, i), (_w, l, _p) in out.items() if k in F1}
    assert {x: y for x, y in lev.items() if y != "no word"} == want
    ww = pd.read_csv(tmp_path / "o" / "MARKER_WORDS.tsv.gz", sep="\t", comment="#", keep_default_na=False)
    g = ww[ww.place != "junction"]
    assert {(r.copy_id, r.start0, r.word, r.level) for r in g.itertuples()} == {(f"{k[0]}:{k[1]}", i, w, NAMES[l]) for (k, i), (w, l, p) in out.items() if setof[k] and l < 4}
    assert not list((tmp_path / "o").glob("*.unfinished"))
    assert len(ww) - len(g) == sum(l < 4 for _k, _w, l in jr)
    # the planted answers
    assert C.loc["A:a1"].copy_specific_CDS == 0 and 0 < C.loc["A:a2"].copy_specific_CDS <= K         # one base apart; the word of a1 there also lies in B outside every gene
    assert C.loc["A:a3"].told_apart_by == "coding words" and C.loc["A:a2"].words_upstream < C.loc["A:a1"].words_upstream


def test_only_a_reported_gene_takes_one_copy_away(tmp_path):
    n = {}
    for x in (False, True):
        d = tmp_path / str(x)
        d.mkdir()
        a, *_ = world(d, nested=x)
        MC.main(["word-catalogue", *a, "--other-genes", "listed", "--out", str(d / "o")])
        n[x] = R(d / "o" / "COPIES.tsv").set_index("copy_id")
    assert n[True].loc["A:solo"].copy_specific_CDS == n[False].loc["A:solo"].copy_specific_CDS > 0       # `host` lies over the whole gene but is not reported
    assert n[True].loc["B:solo"].copy_specific_CDS == 0 < n[False].loc["B:solo"].copy_specific_CDS            # `twin` is reported: these words do not tell the two apart


def test_junction_words_of_genes_outside_the_table(tmp_path):
    a, *_ = world(tmp_path)
    n = {}
    for o in ("all", "listed"):
        MC.main(["word-catalogue", *a, "--other-genes", o, "--out", str(tmp_path / o)])
        n[o] = R(tmp_path / o / "WORDS_BY_PLACE.tsv").set_index(["set", "place", "level"]).loc[("cluster", "junction", "not specific")].different_words
    assert n["all"] > n["listed"]                                                                      # the junction of `nc` counts only when all genes are used


def test_sample_is_a_part_of_the_full_count_and_exact_places_stay_exact(tmp_path):
    a, *_ = world(tmp_path)
    MC.main(["word-catalogue", *a, "--out", str(tmp_path / "f")])
    MC.main(["word-catalogue", *a, "--sample", "4", "--exact-sets", "cluster", "--out", str(tmp_path / "s")])
    f, s = R(tmp_path / "f" / "WORDS_BY_PLACE.tsv"), R(tmp_path / "s" / "WORDS_BY_PLACE.tsv")
    key, col = ["set", "place", "level"], ["different_words", "only_in_A", "only_in_B", "in_several_genomes"]
    e = s[s.count_type == "EXACT"].set_index(key)
    assert set(e.index.get_level_values(0)) == {"cluster", "single"} and set(e.loc["single"].index.get_level_values(0)) == {"junction"}
    pd.testing.assert_frame_equal(e[col], f.set_index(key)[col].loc[e.index])
    q = s[s.count_type != "EXACT"].set_index(key)
    full = f.set_index(key).loc[q.index]
    assert (q.words_counted <= full.words_counted).all() and (q.different_words == 4 * q.words_counted).all()
    assert ((q.low95 <= full.different_words) & (full.different_words <= q.high95)).mean() > .85
    c = R(tmp_path / "s" / "COPIES.tsv").set_index("copy_id")
    assert c.loc["A:solo"].told_apart_by == "not counted in full" and np.isnan(c.loc["A:solo"].words_CDS)
    assert R(tmp_path / "s" / "CHECKS.tsv").iloc[0].value == 0 or K < 20


def test_sample_share_is_fair():
    rng = np.random.default_rng(2)
    w = np.unique(rng.integers(0, 1 << 62, 200_000, dtype=np.uint64))
    for S in (2, 16):
        assert abs(W.in_sample(w, S).mean() * S - 1) < .05
    with pytest.raises(ValueError):
        W.in_sample(w, 3)


def test_refusals(tmp_path):
    a, _G, _g, t = world(tmp_path)
    o = ["--out", str(tmp_path / "x")]
    for bad in (["--sample", "3"], ["--exact-places", "exon"], ["--exact-sets", "no"], ["--map", "cluster=no"], ["--levels", "clan"]):
        with pytest.raises(SystemExit):
            MC.main(["word-catalogue", *a, *bad, *o])
    u = t.copy()
    u.loc[0, "gene"] = "unknown"
    u.to_csv(tmp_path / "genes.tsv", sep="\t", index=False)
    with pytest.raises(SystemExit, match="not in the GFF3"):
        MC.main(["word-catalogue", *a, *o])
    u = t.assign(transcript=["t-a2"] + [""] * (len(t) - 1))
    u.to_csv(tmp_path / "genes.tsv", sep="\t", index=False)
    with pytest.raises(SystemExit, match="not a transcript of its gene"):
        MC.main(["word-catalogue", *a, *o])
    assert not list((tmp_path / "x").glob("*.tsv*"))                                                   # refused before anything is written


def test_page_draws_the_numbers_of_the_tables(tmp_path):
    pytest.importorskip("matplotlib")
    a, *_ = world(tmp_path)
    MC.main(["word-catalogue", *a, "--map", "family=F1", "--min-words", "5", "--out", str(tmp_path / "o")])
    MC.main(["word-catalogue-page", "--catalogue", str(tmp_path / "o"), "--dpi", "80", "--label", "cluster=cluster copies", "--out", str(tmp_path / "page")])
    v = pd.read_csv(tmp_path / "page_VALUES.tsv", sep="\t")
    assert (tmp_path / "page.png").stat().st_size > 10_000 and (tmp_path / "page.pdf").exists()
    S = R(tmp_path / "o" / "WORDS_BY_PLACE.tsv").set_index(["set", "place", "level"])
    A = v[(v.panel == "A") & v.quantity.isin(NAMES)]
    assert len(A) >= 25 and all(float(r.value) == S.loc[("cluster", r.item, r.quantity)].different_words for r in A.itertuples())
    C = R(tmp_path / "o" / "COPIES.tsv")
    c = C[(C.set == "cluster") & (C.family == "F1")]
    e = v[(v.panel == "E") & (v.item == "F1")].set_index("quantity").value
    assert int(e["copies"]) == len(c) and float(e["share told apart, coding words"]) == round((c.told_apart_by == "coding words").mean(), 4)
    assert set(v[v.panel == "D"].item) >= {"A:a1", "A:a3"}
    with pytest.raises(SystemExit, match="one or two of"):
        MC.main(["word-catalogue-page", "--catalogue", str(tmp_path / "o"), "--sets", "nobody", "--out", str(tmp_path / "q")])
    with pytest.raises(SystemExit, match="no CATALOGUE.json"):
        MC.main(["word-catalogue-page", "--catalogue", str(tmp_path), "--out", str(tmp_path / "q")])


# ------------------------------------------------------------------------------------ faults found by the independent check of 29 Dec 2026
def plain(tmp, genes, rows, genomes=("A",), extra=""):
    """genes {genome: [(name, dna of the gene, strand, exons, upstream dna)]}, one after the other; rows = table of the genes; no CDS unless `cds`"""
    a = []
    for h in genomes:
        s, g = "", ["##gff-version 3\n"]
        for name, dna, st, ex, up in genes[h]:
            s += up if st == "+" else ""
            b, n = len(s), len(dna)
            s += dna if st == "+" else rc(dna)
            g.append(f"{h}1\t.\tgene\t{b + 1}\t{b + n}\t.\t{st}\t.\tID={name}\n")
            for x, y in ex or []:
                x, y = (b + x, b + y) if st == "+" else (b + n - y, b + n - x)
                g += [f"{h}1\t.\t{f}\t{x + 1}\t{y}\t.\t{st}\t0\tParent=t-{name}\n" for f in ("exon", "CDS")]
            if ex:
                g.append(f"{h}1\t.\tmRNA\t{b + 1}\t{b + n}\t.\t{st}\t.\tID=t-{name};Parent={name}\n")
            s += "" if st == "+" else up
        (tmp / f"{h}.fa").write_bytes(f">{h}1\n{s}\n".encode())
        (tmp / f"{h}.fa.fai").write_text(f"{h}1\t{len(s)}\t{len(h) + 3}\t{len(s)}\t{len(s) + 1}\n")
        (tmp / f"{h}.gff3").write_text("".join(g) + extra)
        a += ["--genome", f"{h}={tmp / h}.fa", "--gff", f"{h}={tmp / h}.gff3"]
    pd.DataFrame(rows).to_csv(tmp / "g.tsv", sep="\t", index=False)
    return ["word-catalogue", *a, "--genes", str(tmp / "g.tsv"), "-k", str(K), "--threads", "1"]


def seq(seed):
    r = random.Random(seed)
    return lambda n: "".join(r.choice("ACGT") for _ in range(n))


def test_share_of_the_map_uses_only_words_of_the_gene(tmp_path):
    pytest.importorskip("matplotlib")
    d = seq(3)
    e = [(0, 100), (200, 300)]
    g = {"A": [("p", d(300), "+", e, d(150)), ("m", d(300), "-", e, d(150))]}
    a = plain(tmp_path, g, [dict(genome="A", gene=x, set="s", fam="F") for x in "pm"])
    MC.main([*a, "--levels", "fam", "--upstream", "120", "--map", "fam=F", "--out", str(tmp_path / "o")])
    MC.main(["word-catalogue-page", "--catalogue", str(tmp_path / "o"), "--dpi", "80", "--out", str(tmp_path / "p")])
    v = pd.read_csv(tmp_path / "p_VALUES.tsv", sep="\t")
    x = v[(v.panel == "D") & v.quantity.str.startswith("share")].set_index("item").value.astype(float)
    assert x.to_dict() == {"A:p": 1.0, "A:m": 1.0}


def test_unreadable_gene_and_gene_without_model_are_not_assessed(tmp_path):
    pytest.importorskip("matplotlib")
    d = seq(4)
    e = [(0, 100), (200, 300)]
    g = {"A": [("ok", d(300), "+", e, d(50)), ("ok2", d(300), "+", e, d(50)), ("dark", "N" * 300, "+", e, d(50)), ("bare", d(300), "+", None, d(50))]}
    a = plain(tmp_path, g, [dict(genome="A", gene=x, set="s", fam="1") for x in ("ok", "ok2", "dark", "bare")] + [])
    MC.main([*a, "--levels", "fam", "--upstream", "0", "--out", str(tmp_path / "o")])
    c = R(tmp_path / "o" / "COPIES.tsv").set_index("gene")
    assert c.told_apart_by.to_dict() == dict(ok="coding words", ok2="coding words", dark="no readable sequence", bare="no gene model")
    w = [x for x in c if x.startswith(("words_", "copy_specific_", "CDS_words", "level_"))]
    assert c.loc["dark", w].isna().all() and np.isnan(c.loc["bare"].words_CDS) and c.loc["bare"].level_one_copy == 286
    (tmp_path / "n.tsv").write_text("value\tlabel\n1\t7\n")
    MC.main(["word-catalogue-page", "--catalogue", str(tmp_path / "o"), "--dpi", "80", "--groups", str(tmp_path / "n.tsv"), "--out", str(tmp_path / "p")])
    v = pd.read_csv(tmp_path / "p_VALUES.tsv", sep="\t", dtype=str)
    x = v[(v.panel == "E") & (v.item == "1")].set_index("quantity").value                               # the family `1` stays text
    assert x["copies"] == "2" and x["copies not assessed, left out"] == "2" and float(x["share told apart, coding words"]) == 1


def test_numbers_as_names_with_an_empty_cell(tmp_path):
    pytest.importorskip("matplotlib")
    d = seq(5)
    g = {"A": [(x, d(200), "+", [(0, 200)], d(40)) for x in "abc"]}
    a = plain(tmp_path, g, [dict(genome="A", gene=x, set="1", fam=f) for x, f in (("a", "1"), ("b", "1"), ("c", ""))])
    MC.main([*a, "--levels", "fam", "--out", str(tmp_path / "o")])
    MC.main(["word-catalogue-page", "--catalogue", str(tmp_path / "o"), "--dpi", "80", "--out", str(tmp_path / "p")])
    v = pd.read_csv(tmp_path / "p_VALUES.tsv", sep="\t", dtype=str)
    assert set(v[v.panel == "E"].item) == {"1"}


def test_single_in_own_genome_ignores_the_other_genome(tmp_path):
    d = seq(6)
    x, tw = d(200), d(200)
    g = {"A": [("a", x, "+", [(0, 200)], d(40)), ("t1", tw, "+", [(0, 200)], d(40)), ("t2", tw, "-", [(0, 200)], d(40))], "B": [("b", x, "-", [(0, 200)], d(40))]}
    a = plain(tmp_path, g, [dict(genome="A", gene=y, set="s") for y in ("a", "t1", "t2")] + [dict(genome="B", gene="b", set="s")], ("A", "B"))
    MC.main([*a, "--out", str(tmp_path / "o")])
    c = R(tmp_path / "o" / "COPIES.tsv").set_index("gene")
    assert c.CDS_words_single_in_own_genome.to_dict() == dict(a=186, t1=0, t2=0, b=186) and (c.copy_specific_CDS == 0).all()


def test_refused_names_folders_and_files(tmp_path):
    d = seq(7)
    g = {"A": [(x, d(200), "+", [(0, 200)], d(40)) for x in "ab"]}
    rows = [dict(genome="A", gene=x, set="s", copy="c", exons="e", words_x="w", **{"my fam": "f", "my_fam": "f"}) for x in "ab"]
    a = plain(tmp_path, g, rows)
    for bad in ("copy", "set", "exons", "words_x", "my fam,my_fam"):
        with pytest.raises(SystemExit, match="rename the column"):
            MC.main([*a, "--levels", bad, "--out", str(tmp_path / "x")])
    MC.main([*a, "--out", str(tmp_path / "o")])
    with pytest.raises(SystemExit, match="earlier run"):
        MC.main([*a, "--out", str(tmp_path / "o")])
    for extra, m in (("A1\t.\tgene\t5\t9\t.\t+\t.\tName=x\n", "without ID"), ("A1\t.\tgene\t5\t99999\t.\t+\t.\tID=far\n", "ends behind its contig")):
        a = plain(tmp_path, g, rows, extra=extra)
        with pytest.raises(SystemExit, match=m):
            MC.main([*a, "--out", str(tmp_path / "y")])


def test_exons_below_a_primary_transcript_are_found(tmp_path):
    p = tmp_path / "m.gff3"
    p.write_text("c\t.\tgene\t1\t90\t.\t+\t.\tID=g\nc\t.\tprimary_transcript\t1\t90\t.\t+\t.\tID=p;Parent=g\nc\t.\tmiRNA\t1\t30\t.\t+\t.\tID=m;Parent=p\nc\t.\texon\t1\t30\t.\t+\t.\tParent=m\n")
    assert dict(W.read_gff(p)[1]) == {"g": ["m"]}


def test_intervals_and_words_needed_from_a_sample():
    rng = np.random.default_rng(1)
    for n, S in ((200, 16), (150, 64), (5000, 16)):
        x = rng.binomial(n, 1 / S, 2000)
        q = {v: W.interval(int(v), 10 ** 6, S)[:2] for v in set(x)}
        assert np.mean([q[v][0] <= n <= q[v][1] for v in x]) > .94
    assert W.interval(0, 100, 16)[0] == 0 and 50 < W.interval(0, 100, 16)[1] < 60
    from kweave_measure.ports_wordcatalogue import intron_words
    assert [intron_words(31, s) for s in (1, 8, 16, 32, 64)] == [31, 4, 2, 2, 2]


def test_shortened_text_is_reported():
    pytest.importorskip("matplotlib")
    from kweave_measure import wordpage as P
    p = P.Page()
    p.fit(5, 5, "a sentence that does not fit into the room", 10)
    assert p.problems()[0][0] == "shortened"
    p.plt.close(p.fig)


def test_a_failed_read_is_tried_again_and_a_short_one_never_used(monkeypatch):
    fai, n = {"c": (10, 0, 10, 11)}, []
    monkeypatch.setattr(W.time, "sleep", lambda s: n.append(s))
    answers = [OSError(22, "Invalid argument"), b"ACG", b"ACGTACGTAC"]

    def fake(*_a):
        x = answers.pop(0)
        if isinstance(x, OSError):
            raise x
        return x
    monkeypatch.setattr(W.core, "fetch", fake)
    assert W.read("p", fai, "c", 0, 10) == b"ACGTACGTAC" and n == [1, 2]
    monkeypatch.setattr(W.core, "fetch", lambda *_a: b"ACG")
    with pytest.raises(OSError, match="3 of 10 bases"):
        W.read("p", fai, "c", 0, 10)
