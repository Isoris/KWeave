"""WL174 port (WL142 MS25, 28 Dec 2026): low-call calibration, planted cases with known answers."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from kweave_measure import cli as MC, lowcall as LC  # noqa: E402

SEED = 5


def W(df, p):
    df.to_csv(p, sep="\t", index=False)
    return str(p)


def R(p):
    return pd.read_csv(p, sep="\t", comment="#", keep_default_na=False, na_values=[""])


def plant(tmp, n_ctl=30, n_real=24, ns=24, depth=12.0, reg=8, wpr=20):
    """six full-sib families of four; r0 lost whole in family 0; r1 loses half of its regions in s4 and s5; r2 reduced in all its words
    in s8 and s9; r3 low everywhere; clusters of 3 copies; 8 stable control groups of 3 copies (g*)."""
    rng = np.random.default_rng(SEED)
    S = [f"s{i}" for i in range(ns)]
    ids = [f"c{i}" for i in range(n_ctl)] + [f"r{i}" for i in range(n_real)] + [f"g{i}" for i in range(24)]
    f = np.ones((len(ids), ns))
    ix = {t: i for i, t in enumerate(ids)}
    f[ix["r0"], :4] = 0
    f[ix["r2"], [8, 9]] = 0.03
    f[ix["r3"]] = 0
    rows, cnt = [], []
    for t in ids:
        for r in range(reg):
            for w in range(wpr):
                g = int(rng.integers(13, 18))
                m = depth * f[ix[t]].copy()
                if t == "r1" and r < 7:
                    m[[4, 5]] = 0
                rows.append((t, r, g))
                cnt.append(rng.poisson(m))
    wd = pd.concat([pd.DataFrame(rows, columns=["target", "region", "gc"]), pd.DataFrame(cnt, columns=S)], axis=1)
    cg = np.repeat(np.arange(13, 18), 400)
    cw = pd.concat([pd.DataFrame(dict(gc=cg)), pd.DataFrame(rng.poisson(depth, (len(cg), ns)), columns=S)], axis=1)
    T = pd.DataFrame(dict(target=ids, readable=1, single_copy_control=[int(t[0] == "c") for t in ids], contig=[f"k{i % 5}" for i in range(len(ids))],
                          cluster=[f"K{int(t[1:]) // 3}" if t[0] == "r" else "" for t in ids], control_group=[f"G{int(t[1:]) // 3}" if t[0] == "g" else "" for t in ids]))
    G = pd.DataFrame(dict(sample=S, family=[f"F{i // 4}" for i in range(ns)]))
    return [W(x, tmp / n) for x, n in ((T, "t.tsv"), (wd, "w.tsv"), (cw, "cw.tsv"), (G, "g.tsv"))]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("lc")
    t, w, c, g = plant(tmp)
    MC.main(["low-call", "--targets", t, "--words", w, "--control-words", c, "--groups", g, "--min-class", "100", "--draws", "5000", "--null-draws", "200",
             "--permutations", "400", "--colow-draws", "50", "--control-pairs", "60", "--out", str(tmp / "o")])
    return tmp / "o"


def test_POS_planted_low_calls_and_nothing_else(run):
    L = R(run / "LOW_CALLS.tsv")
    want = {("r0", f"s{i}") for i in range(4)} | {("r1", "s4"), ("r1", "s5"), ("r2", "s8"), ("r2", "s9")} | {("r3", f"s{i}") for i in range(24)}
    assert set(zip(L.target, L["sample"])) == want
    assert (R(run / "LAYERS.tsv").set_index("layer").state.drop("alternative_words").str.startswith("RUN")).all()


def test_POS_pattern_states(run):
    L = R(run / "LOW_CALLS.tsv").set_index(["target", "sample"]).pattern_state
    assert L["r1"].str.startswith("MARKERS_SUBSET_LOST").all()
    assert (L["r0"] == "MARKERS_ALL_ABSENT").all()
    assert not L["r2"].str.startswith("MARKERS_SUBSET_LOST").any()
    assert L["r3"].str.startswith(LC.INSUFFICIENT).all()                   # low in every sample: no reference


def test_NEG_POS_pattern_controls_are_written(run):
    c = R(run / "REGION_PATTERN_CONTROLS.tsv").set_index("control")
    assert c.pairs.eq(60).all() and c.state[[x for x in c.index if x.startswith("POS+")]].eq("pass").all()
    assert c.share_P_le_0_05[c.index[0]] <= 0.15


def test_POS_inherited_loss_and_NEG_unrelated_loss(run):
    L = R(run / "LOW_CALLS.tsv").set_index(["target", "sample"])
    assert (L.loc["r0"].consistent_inheritance == "yes").all() and (L.loc["r0"].sibs_low == 3).all()
    assert L.loc["r3"].consistent_inheritance.str.startswith("not testable").all()
    c = R(run / "INHERITANCE_CONTROLS.tsv")                       # 8 testable cells here: too few for a 5 % gate, and the table says so
    assert (c.testable_cells < 20).all() and c.state.str.startswith("NOT_ASSESSED").all()


def test_NEG_fake_family_rate_against_two_gates():
    rng = np.random.default_rng(4)
    fam = [f"F{i // 5}" for i in range(60)]
    low = rng.random((60, 60)) < .05                              # NEG: losses unrelated to family
    t = LC.fake_family_rate(low, np.where(low, 0.0, 1.0), fam, B=200, reps=2)
    assert (t.testable_cells >= 100).all() and (t.state == "pass").all()
    strict = LC.fake_family_rate(low, np.where(low, 0.0, 1.0), fam, B=200, reps=2, gate=t.share_yes.max() * .99) if t.share_yes.max() > 0 else t.assign(state='fail')
    assert 'pass' not in set(strict.state[strict.share_yes == t.share_yes.max()])                  # the same rates fail a gate just below them


def test_NEG_expected_low_near_zero_and_thresholds(run):
    e = R(run / "EXPECTED_LOW.tsv")
    assert e.P_low_control_regions_max.max() < 1e-3
    t = R(run / "THRESHOLD_REPORT.tsv")
    d = t[t.declared_rule == "yes"]
    assert len(d) == 1 and d.control_low.iloc[0] == 0 and d.pseudo_low.iloc[0] == 0 and d.real_low.iloc[0] == 32


def test_clusters_control_rate_and_all_low_copy_is_not_variable(run):
    q = R(run / "CONTROL_COPY_RATE.tsv").iloc[0]
    assert q.copies == 24 and q.copies_variable == 0 and 0 < q.q_up95 < 0.2
    C = R(run / "CLUSTERS.tsv").set_index("cluster")
    assert C.observed_positive["K0"] == "yes" and C.observed_positive["K1"] == "no"           # K1 holds r3, low in all samples
    assert (C.calibration_support == "supported").all()


def test_NEG_missing_is_never_low():
    low, st = LC.states([[0.0, np.nan, 0.1, 0.5]], [[0.0, 0.0, 0.5, 0.1]], [True])
    assert list(st[0]) == [LC.LOW, LC.NA, LC.F_ONLY, LC.D_ONLY] and low.sum() == 1
    assert LC.states([[0.0]], [[0.0]], [False])[1][0, 0] == LC.NA


def test_undeclared_families_are_not_pooled():
    low = np.zeros((1, 8), bool)
    low[0, :4] = True
    t = LC.inheritance(low, np.where(low, 0.0, 1.0), [""] * 8, B=50)
    assert (t.sibs == 0).all() and t.consistent_inheritance.str.startswith("not testable").all()


def test_mendel_known_values():
    assert LC.mendel((0, 0, 4))[0] < 0.01 and LC.mendel((2, 2, 0))[1] == "het_x_hom" and LC.mendel((4, 0, 0))[1] == "hom_x_hom"


def test_POS_word_miss_recovers_planted_absent_share():
    rng = np.random.default_rng(1)
    n = 6000
    k = rng.choice(3, n, p=[0.1, 0.2, 0.7])
    T, E, M2, M1, _ = LC.word_miss(rng.poisson(np.array([0, 5, 10])[k])[:, None], np.repeat([14, 15, 16], n // 3), ["a"])
    r = T.iloc[0]
    assert abs(r.absent_word_share - 0.1) < 0.02 and abs(r.one_haplotype_share - 0.2) < 0.06 and r.AIC_mix3 < r.AIC_nb


def test_NEG_coverage_problem_flag():
    rng = np.random.default_rng(2)
    D = rng.normal(1, 0.1, (50, 20))
    D[:20, 3] = 0.3
    q = LC.sample_qc(np.ones_like(D), D, np.ones(50, bool), np.ones(50, bool), [f"s{i}" for i in range(20)], low=np.zeros(D.shape, bool))
    assert list(q["sample"][q.COVERAGE_PROBLEM == "FLAG"]) == ["s3"]


def test_POS_alternative_recovered_and_NEG_no_alternative():
    n = 20
    low = np.zeros((3, n), bool)
    low[0, 0] = low[2, 1] = True
    D = np.vstack([np.where(low[0], 0, 1.0), np.r_[1.0, np.full(n - 1, 0.02)], np.where(low[2], 0, 1.0)])
    t = LC.alternative_recovery(low, {0: [1]}, D, D, alpha=0.06)
    assert t.recovery_state[0] == "ALTERNATIVE_WORDS_RECOVERED" and t.recovery_state[1].startswith("NOT_MEASURABLE")


def test_cells_only_run_names_what_was_not_run(tmp_path):
    T = pd.DataFrame(dict(target=["a", "b"], readable=[1, 1], single_copy_control=[0, 0]))
    c = pd.DataFrame(dict(target=["a", "a", "b"], sample=["x", "y", "x"], found=[0.0, 1, 1], dosage=[0.0, 1, 1]))
    MC.main(["low-call", "--targets", W(T, tmp_path / "t"), "--cells", W(c, tmp_path / "c"), "--out", str(tmp_path / "o")])
    s = R(tmp_path / "o" / "LAYERS.tsv").set_index("layer")
    assert (s.state == "NOT_RUN").all() and s.reason.notna().all() and len(R(tmp_path / "o" / "LOW_CALLS.tsv")) == 1
    with pytest.raises(SystemExit):
        MC.main(["low-call", "--targets", str(tmp_path / "t"), "--out", str(tmp_path / "o2")])


def test_NEG_random_low_calls_are_no_effect_and_POS_bad_samples_are_named():
    rng = np.random.default_rng(3)
    contig = ["s%d" % (i % 8) for i in range(40)]
    neg = LC.colowness(rng.random((40, 30)) < .12, contig, draws=60, trades=200)
    st = neg.locus_or_sample[neg.locus_or_sample != "not testable"]
    assert len(st) >= 20 and (st == "no_shared_sample_pattern_found").mean() > .7
    low = rng.random((40, 30)) < .02
    low[:, :4] |= rng.random((40, 4)) < .8                                 # four bad samples
    pos = LC.colowness(low, contig, draws=60, trades=200)
    st = pos.locus_or_sample[pos.locus_or_sample != "not testable"]
    assert (st == "sample_effect").mean() > .7
    assert not {"locus_effect"} & (set(neg.locus_or_sample) | set(pos.locus_or_sample))
