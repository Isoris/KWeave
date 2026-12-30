"""Planted tests of the KWeave default follow-up (nkmer.followup; written in lane WL73). Fake reference, fake fish, fake pedigree: no read set of a fish is opened."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nkmer import followup as KF  # noqa: E402
from nkmer import result_state as RS, core  # noqa: E402

K = 31
READ = 150
DEPTH = 24.0          # one joint = one site: its count is one Poisson draw (at depth 6 the junction dosage of a planted joint ranged 0.5-1.5)
DEL = (17350, 25120)            # planted interval whose words are not found (0-based, half open); the target copies lie inside
TARGET = (18000, 24000)


def make_reference(tmp, n=42000, seed=5):
    rng = np.random.default_rng(seed)
    seq = "".join(np.array(list("ACGT"))[rng.integers(0, 4, n)])
    seq = seq[:30000] + seq[5000:5600] + seq[30600:]            # a 600-bp duplicate: its words are not single-copy
    fa = os.path.join(tmp, "ref.fa")
    with open(fa, "w", newline="\n") as fh:
        fh.write(">chrT\n")
        for i in range(0, len(seq), 80):
            fh.write(seq[i:i + 80] + "\n")
    with open(fa + ".fai", "w", newline="\n") as fh:
        fh.write(f"chrT\t{len(seq)}\t6\t80\t81\n")
    return fa, seq


def reads_of(seq, deletion=None, junction_reads=True, depth=DEPTH, seed=1, het=False):
    """Records (flag, ref, pos0, mapq, cigar, seq, qual, name) of a fish. deletion: the segment is missing on both homologues
    (het: on one). Reads over the joint are placed on the side that holds more bases, the rest soft-clipped.
    junction_reads=False: reads over the joint are left out (interval words not found, no junction evidence)."""
    rng = np.random.default_rng(seed)
    recs = []

    def haplotype(dele, d):
        g = seq if dele is None else seq[:dele[0]] + seq[dele[1]:]
        n = rng.poisson(d * len(g) / READ)
        for s in rng.integers(0, len(g) - READ, n):
            s = int(s)
            r = g[s:s + READ]
            if dele is None or s + READ <= dele[0]:
                recs.append((0, "chrT", s, 60, (("M", READ),), r.encode(), None, "r"))
            elif s >= dele[0]:
                recs.append((0, "chrT", s + dele[1] - dele[0], 60, (("M", READ),), r.encode(), None, "r"))
            elif junction_reads:
                a = dele[0] - s
                if a >= READ - a:
                    recs.append((0, "chrT", s, 60, (("M", a), ("S", READ - a)), r.encode(), None, "r"))
                else:
                    recs.append((0, "chrT", dele[1], 60, (("S", a), ("M", READ - a)), r.encode(), None, "r"))
    if het:
        haplotype(deletion, depth / 2)
        haplotype(None, depth / 2)
    else:
        haplotype(deletion, depth)
    return recs


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = str(tmp_path_factory.mktemp("kf"))
    fa, seq = make_reference(tmp)
    targets = pd.DataFrame([dict(target="famX|Gar_words", contig="chrT", start0=TARGET[0], end=TARGET[1])])
    plan = KF.followup_plan(targets, fa, KF.reference_counter(fa, K, threads=1), pad=14000, k=K, step=200, per_tile=3)
    fish = dict(MISSING_JUNCTION=reads_of(seq, DEL, True, seed=1), MISSING_NO_JUNCTION=reads_of(seq, DEL, False, seed=2),
                NORMAL=reads_of(seq, None, seed=3), HET=reads_of(seq, DEL, True, seed=4, het=True))
    W = plan["words"]
    counts = {f: KF.count_words_in_records(r, W.kmer_int.to_numpy(np.uint64), K) for f, r in fish.items()}
    cd = {f: DEPTH * (READ - K + 1) / READ for f in fish}
    return dict(fa=fa, seq=seq, plan=plan, fish=fish, counts=counts, cd=cd)


def states_table(states):
    return pd.DataFrame([dict(sample=s, target="famX|Gar_words", result_state=st, dosage_estimate=d) for s, (st, d) in states.items()])


def test_tiling_words_single_copy(world):
    W, T = world["plan"]["words"], world["plan"]["tiles"]
    n = KF.reference_counter(world["fa"], K, threads=1)(W.kmer_int.to_numpy(np.uint64))
    assert (n == 1).all()
    dup = T[(T.tile_start0 >= 5200) & (T.tile_end <= 5400)]         # tiles inside the duplicated block: no single-copy word
    assert len(dup) and (dup.n_words == 0).all()
    assert (W.groupby("tile").pos0.apply(lambda x: (np.diff(np.sort(x)) >= K).all())).all()
    assert (W.groupby("tile").size() <= 3).all()


def test_count_words_in_records_matches_naive(world):
    W = world["plan"]["words"].iloc[:200]
    recs = world["fish"]["NORMAL"][:400]
    got = KF.count_words_in_records(recs, W.kmer_int.to_numpy(np.uint64), K)
    naive = np.zeros(len(W), int)
    pos = {int(k): i for i, k in enumerate(W.kmer_int)}
    for r in recs:
        km, _ = core.kmers_of(r[5], K)
        for x in km:
            if int(x) in pos:
                naive[pos[int(x)]] += 1
    assert (got == naive).all() and got.sum() > 0


def run(world, states, fishes=None):
    f = fishes or list(states)
    return KF.default_followup(states_table(states), world["plan"], {x: world["counts"][x] for x in f}, {x: world["fish"][x] for x in f},
                               world["cd"], world["fa"], k=K)


def test_missing_segment_with_junction_reads_is_junction_supported(world):
    """Planted test 1: fake fish missing a segment, junction reads present -> NOT_FOUND_JUNCTION_SUPPORTED, breakpoints exact."""
    out = run(world, {"MISSING_JUNCTION": ("NOT_FOUND", 0.0)})
    assert out["states"].result_state.tolist() == ["NOT_FOUND_JUNCTION_SUPPORTED"]
    r = out["runs"]
    assert len(r) == 1
    assert r.left_breakpoint_min[0] <= DEL[0] <= r.left_breakpoint_max[0] + K
    assert r.right_breakpoint_min[0] - K <= DEL[1] <= r.right_breakpoint_max[0]
    assert abs(r.run_start0[0] - DEL[0]) <= 400 and abs(r.run_end[0] - DEL[1]) <= 400
    j = out["junction"].iloc[0]
    assert (j.left_breakpoint, j.right_breakpoint) == DEL and j.segment_bp == DEL[1] - DEL[0]
    assert j.junction_criteria_met and j.junction_n_words >= 10 and 0.6 < j.junction_dosage < 1.5


def test_missing_segment_without_junction_reads_stays_not_found(world):
    """Planted test 2: the segment's words are not found, no read joins the flanks -> NOT_FOUND (not the junction tier)."""
    out = run(world, {"MISSING_NO_JUNCTION": ("NOT_FOUND", 0.0)})
    assert out["states"].result_state.tolist() == ["NOT_FOUND"]
    assert len(out["runs"]) == 1 and len(out["junction"]) == 0


def test_junction_words_of_another_fish_not_counted_in_fish_without_them(world):
    """NEG-: the junction words of the planted joint counted in the normal fish and in the no-junction fish -> 0."""
    out = run(world, {"MISSING_JUNCTION": ("NOT_FOUND", 0.0)})
    jw = out["junction_words"]
    for f in ("NORMAL", "MISSING_NO_JUNCTION"):
        assert KF.count_words_in_records(world["fish"][f], jw.kmer_int.to_numpy(np.uint64), K).sum() == 0
    het = KF.count_words_in_records(world["fish"]["HET"], jw.kmer_int.to_numpy(np.uint64), K)
    d = het.mean() / world["cd"]["HET"]
    assert 0.2 < d < 0.9                                             # one homologue: about half the control dosage


def test_normal_fish_has_no_run_and_is_not_triggered(world):
    st = {"NORMAL": ("DOSAGE_ESTIMATED", 1.0)}
    out = run(world, st)
    assert out["states"].result_state.tolist() == ["DOSAGE_ESTIMATED"] and len(out["profiles"]) == 0
    W, T = world["plan"]["words"], world["plan"]["tiles"]
    p = KF.tile_profile(W, world["counts"]["NORMAL"], T, world["cd"]["NORMAL"])
    assert len(KF.not_covered_runs(p, W, world["counts"]["NORMAL"])) == 0
    assert (p.state[p.n_words > 0] == "covered").mean() > 0.98


def test_low_signal_keeps_state_but_gets_the_followup(world):
    """A LOW_SIGNAL row (one homologue missing the segment) triggers the follow-up; the state is not upgraded."""
    out = run(world, {"HET": ("LOW_SIGNAL", 0.5)})
    assert out["states"].result_state.tolist() == ["LOW_SIGNAL"]
    assert len(out["profiles"]) > 0 and len(out["runs"]) == 0       # the other homologue covers every tile


def test_must_fail_wrong_breakpoints_give_no_support(world):
    """Junction words built for a joint that does not exist in the fish (shifted by 500 bp) are not found."""
    seq = world["seq"]
    w = RS.junction_words(seq[DEL[0] - 500 - K:DEL[0] - 500], seq[DEL[1] + 500:DEL[1] + 500 + K], K)
    c = KF.count_words_in_records(world["fish"]["MISSING_JUNCTION"], w.kmer_int.to_numpy(np.uint64), K)
    row = RS.junction_row("MISSING_JUNCTION", "famX|Gar_words", c, world["cd"]["MISSING_JUNCTION"])
    st = KF.apply_junction_tier(states_table({"MISSING_JUNCTION": ("NOT_FOUND", 0.0)}), pd.DataFrame([row]))
    assert st.result_state.tolist() == ["NOT_FOUND"] and c.sum() == 0


def test_microhomology_joint_is_one_candidate(tmp_path):
    """Flanks that share 4 bases at the joint: right-clip and left-clip reads differ by the microhomology; one candidate."""
    rng = np.random.default_rng(8)
    seq = "".join(np.array(list("ACGT"))[rng.integers(0, 4, 6000)])
    a, b = 2000, 4000
    seq = seq[:a - 4] + "GATC" + seq[a:b - 4] + "GATC" + seq[b:]       # the 4 bases before each breakpoint are the same
    recs = reads_of(seq, (a, b), True, depth=20, seed=3)
    cl = KF.clip_clusters(recs, "chrT", [(a - 300, a + 300), (b - 300, b + 300)])
    cand = KF.junction_candidates(cl, seq, 0)
    assert len(cand[cand.placed]) == 1 and cand.segment_bp[0] == b - a and cand.n_reads_right_clip[0] > 0 and cand.n_reads_left_clip[0] > 0
    w = KF.junction_words_for(cand.iloc[0].to_dict(), seq, 0, K)
    c = KF.count_words_in_records(recs, w.kmer_int.to_numpy(np.uint64), K)
    assert (c > 0).mean() > 0.9


def test_cc_report_family_sharing_counts():
    """Planted test 3: fake pedigree. F6 has 5 members, 4 NOT_FOUND; CC5 = F6 + F11 (3 members, none flagged)."""
    ped = pd.DataFrame([dict(sample=f"A{i}", broodstock_family="F6", network_component="CC5") for i in range(5)]
                       + [dict(sample=f"B{i}", broodstock_family="F11", network_component="CC5") for i in range(3)]
                       + [dict(sample="C0", broodstock_family="F13", network_component="CC2"), dict(sample="C1", broodstock_family="F13", network_component="CC2")])
    st = {f"A{i}": ("NOT_FOUND", 0.0) for i in range(4)}
    st.update(A4=("DOSAGE_ESTIMATED", 7.4), B0=("DOSAGE_ESTIMATED", 7.3), B1=("DOSAGE_ESTIMATED", 8.2), B2=("DOSAGE_ESTIMATED", 6.7),
              C0=("LOW_SIGNAL", 0.08), C1=("DOSAGE_ESTIMATED", 2.9), X9=("NOT_FOUND", 0.0))
    rep = KF.cc_report(states_table(st), ped).set_index("sample")
    assert set(rep.index) == {"A0", "A1", "A2", "A3", "C0", "X9"}
    a = rep.loc["A0"]
    assert a.family_sharing.startswith("F6: 4 of 5") and (a.family_n_same_state, a.family_n_tested) == (4, 5)
    assert a.component_sharing.startswith("CC5: 4 of 8") and a.family_members_same_state == "A0;A1;A2;A3"
    assert a.family_not_flagged_n == 1 and a.family_not_flagged_dosage_median == 7.4
    c = rep.loc["C0"]
    assert c.family_sharing.startswith("F13: 1 of 2 LOW_SIGNAL") and c.family_not_flagged_dosage_median == 2.9
    assert rep.loc["X9"].family_sharing == "not in pedigree table"
    text = " ".join(rep.astype(str).to_numpy().ravel()).lower()
    assert "inherit" not in text.replace("no inheritance", "") and "homozyg" not in text and "carrier" not in text


def test_states_agree_with_wl70_assign_states(world):
    """The junction row of this module, given to result_state.assign_states of lane WL70, gives the same tier."""
    out = run(world, {"MISSING_JUNCTION": ("NOT_FOUND", 0.0)})
    J = out["junction"]
    m = pd.DataFrame([dict(sample="MISSING_JUNCTION", target="famX|Gar_words", policy="", unit="copy", n_units_reference=3, n_words_testable=1000,
                           count_sum=0.0, expected_count_at_reference_dosage=18000.0, expected_count_one_unit=6000.0, dosage_estimate=0.0,
                           share_words_seen=0.0, NEG_n_words=10000, NEG_share_words_seen=0.0, NEG_floor_count_p99=0.0, NEG_floor_dosage_p99=0.0,
                           dosage_upper_bound_95=0.0005, control_depth=6.0, n_controls=1000, sample_checks_caller="", sample_checks_caller_pass=True)])
    s = RS.assign_states(m, junction=J, cohort_median={"famX|Gar_words": 3.0}, reference_targets=[])
    assert s.result_state.tolist() == ["NOT_FOUND_JUNCTION_SUPPORTED"]


def test_tiles_not_covered_in_comparison_fish_are_not_informative(world):
    """A stretch that no fish covers (the cohort differs from the assembly) is 'not informative', not a run of the flagged fish."""
    W, T = world["plan"]["words"], world["plan"]["tiles"]
    blind = ((W.pos0 >= 8000) & (W.pos0 < 12000)).to_numpy()            # words that no fish carries (planted)
    cm = world["counts"]["MISSING_JUNCTION"].copy(); cn = world["counts"]["NORMAL"].copy(); ch = world["counts"]["HET"].copy()
    for c in (cm, cn, ch):
        c[blind] = 0
    inf = KF.informative_tiles(W, [cn, ch], T)
    p = KF.tile_profile(W, cm, T, world["cd"]["MISSING_JUNCTION"], informative=inf)
    r = KF.not_covered_runs(p, W, cm)
    assert len(r) == 1 and abs(r.run_start0[0] - DEL[0]) <= 400            # only the planted segment, not the blind stretch
    assert (p.state[(p.tile_start0 >= 8200) & (p.tile_end <= 11800) & (p.n_words > 0)] == "not informative").all()
    p0 = KF.tile_profile(W, cm, T, world["cd"]["MISSING_JUNCTION"])
    assert len(KF.not_covered_runs(p0, W, cm)) == 2                         # without the comparison the blind stretch is a second run


def test_junction_followed_only_at_the_target_run(world):
    """Clip clusters at a run that does not overlap the target are not followed: no junction row from them."""
    W, T = world["plan"]["words"], world["plan"]["tiles"]
    c = world["counts"]["MISSING_JUNCTION"]
    p = KF.tile_profile(W, c, T, world["cd"]["MISSING_JUNCTION"])
    r = KF.not_covered_runs(p, W, c)
    j = KF.junction_followup("MISSING_JUNCTION", "t", world["fish"]["MISSING_JUNCTION"], world["seq"], "chrT", 4000, r, 6.0, K, target_intervals=[(30000, 31000)])
    assert j["row"] is None
    j = KF.junction_followup("MISSING_JUNCTION", "t", world["fish"]["MISSING_JUNCTION"], world["seq"][4000:38000], "chrT", 4000, r, 6.0, K, target_intervals=[TARGET])
    assert j["row"] is not None and j["candidates"].at_run_edges.any()


# ------------------------------------------------------------------ added after the phase-2 verify (2026-12-07)
INSIDE = [(19000, 19400), (21800, 22200)]        # pieces inside the planted interval whose words are found at high count in every fish


def high_count_reads(seq, depth, seed):
    """Reads of the two pieces at `depth` (placed there): words that are high-count in the comparison fish and also found in
    the fish whose interval words are otherwise not found (copies of the pieces elsewhere in the fish, not in the assembly)."""
    rng = np.random.default_rng(seed)
    recs = []
    for a, b in INSIDE:
        for s in rng.integers(a, b - READ, rng.poisson(depth * (b - a) / READ)):
            s = int(s)
            recs.append((0, "chrT", s, 60, (("M", READ),), seq[s:s + READ].encode(), None, "h"))
    return recs


@pytest.fixture(scope="module")
def world_high(world):
    seq, W = world["seq"], world["plan"]["words"]
    fish = dict(SPLIT_JUNCTION=reads_of(seq, DEL, True, seed=11) + high_count_reads(seq, 4 * DEPTH, 12),
                SPLIT_NO_JUNCTION=reads_of(seq, DEL, False, seed=13) + high_count_reads(seq, 4 * DEPTH, 14),
                NORMAL_HIGH=reads_of(seq, None, seed=15) + high_count_reads(seq, 4 * DEPTH, 16))
    counts = {f: KF.count_words_in_records(r, W.kmer_int.to_numpy(np.uint64), K) for f, r in fish.items()}
    return dict(world, fish=fish, counts=counts, cd={f: DEPTH * (READ - K + 1) / READ for f in fish})


def test_interval_split_by_high_count_words_is_reached_by_the_junction_search(world_high):
    """Planted: the interval's words are not found except two pieces with high-count words. The strict runs are split
    (3 runs); the interval rule gives ONE interval, the junction search reaches both edges -> NOT_FOUND_JUNCTION_SUPPORTED."""
    st = {"SPLIT_JUNCTION": ("NOT_FOUND", 0.0), "NORMAL_HIGH": ("DOSAGE_ESTIMATED", 1.0)}
    out = run(world_high, st)
    assert out["states"].set_index("sample").result_state.to_dict() == {"SPLIT_JUNCTION": "NOT_FOUND_JUNCTION_SUPPORTED", "NORMAL_HIGH": "DOSAGE_ESTIMATED"}
    assert len(out["runs"]) == 3
    iv = out["intervals"]
    assert len(iv) == 1 and iv.n_strict_runs_inside[0] == 3 and iv.n_tiles_covered_inside[0] >= 2
    assert iv.n_covered_tiles_high_count_in_comparison[0] >= 2
    assert abs(iv.run_start0[0] - DEL[0]) <= 400 and abs(iv.run_end[0] - DEL[1]) <= 400
    j = out["junction"].iloc[0]
    assert (j.left_breakpoint, j.right_breakpoint) == DEL and j.junction_criteria_met


def test_split_interval_is_also_reached_from_the_strict_runs_by_pairing_across_runs(world_high):
    """The strict runs alone (3 runs at the target): the left edge of the first run is paired with the right edge of the last."""
    W, T = world_high["plan"]["words"], world_high["plan"]["tiles"]
    c = world_high["counts"]["SPLIT_JUNCTION"]
    p = KF.tile_profile(W, c, T, world_high["cd"]["SPLIT_JUNCTION"])
    r = KF.not_covered_runs(p, W, c)
    assert len(r) == 3
    j = KF.junction_followup("SPLIT_JUNCTION", "t", world_high["fish"]["SPLIT_JUNCTION"], world_high["seq"][4000:38000], "chrT", 4000, r,
                             world_high["cd"]["SPLIT_JUNCTION"], K, target_intervals=[TARGET])
    assert j["row"] is not None and (j["row"]["left_breakpoint"], j["row"]["right_breakpoint"]) == DEL and j["row"]["junction_criteria_met"]


def test_split_interval_without_junction_reads_stays_not_found(world_high):
    out = run(world_high, {"SPLIT_NO_JUNCTION": ("NOT_FOUND", 0.0), "NORMAL_HIGH": ("DOSAGE_ESTIMATED", 1.0)})
    assert out["states"].set_index("sample").result_state["SPLIT_NO_JUNCTION"] == "NOT_FOUND"
    assert len(out["intervals"]) == 1 and len(out["junction"]) == 0


def test_normal_fish_with_high_count_pieces_has_no_interval(world_high):
    W, T = world_high["plan"]["words"], world_high["plan"]["tiles"]
    c = world_high["counts"]["NORMAL_HIGH"]
    p = KF.tile_profile(W, c, T, world_high["cd"]["NORMAL_HIGH"])
    assert len(KF.not_covered_intervals(p, W, c)) == 0


def test_interval_without_covered_tile_inside_equals_the_strict_run(world):
    W, T = world["plan"]["words"], world["plan"]["tiles"]
    c = world["counts"]["MISSING_JUNCTION"]
    p = KF.tile_profile(W, c, T, world["cd"]["MISSING_JUNCTION"])
    r, iv = KF.not_covered_runs(p, W, c), KF.not_covered_intervals(p, W, c)
    cols = ["run_start0", "run_end", "n_tiles_not_covered", "left_breakpoint_min", "left_breakpoint_max", "right_breakpoint_min", "right_breakpoint_max"]
    assert len(iv) == 1 and iv.n_tiles_covered_inside[0] == 0 and (r[cols].to_numpy() == iv[cols].to_numpy()).all()


def test_triggered_rows_that_are_not_followed_are_logged(world):
    """A triggered row without tiling word counts, one for a target without plan words, one without records: each gets a row."""
    st = pd.concat([states_table({"MISSING_JUNCTION": ("NOT_FOUND", 0.0), "NO_COUNTS": ("NOT_FOUND", 0.0), "NO_RECORDS": ("LOW_SIGNAL", 0.1)}),
                    pd.DataFrame([dict(sample="MISSING_JUNCTION", target="famY|other", result_state="LOW_SIGNAL", dosage_estimate=0.1)])], ignore_index=True)
    out = KF.default_followup(st, world["plan"], {"MISSING_JUNCTION": world["counts"]["MISSING_JUNCTION"], "NO_RECORDS": world["counts"]["MISSING_NO_JUNCTION"]},
                              {"MISSING_JUNCTION": world["fish"]["MISSING_JUNCTION"]}, dict(world["cd"], NO_RECORDS=world["cd"]["NORMAL"]), world["fa"], k=K, max_flagged_share=None)
    nf = out["not_followed"].set_index(["sample", "target"])
    assert len(nf) == 3
    assert nf.loc[("NO_COUNTS", "famX|Gar_words"), "followed"] == "not followed" and "counts" in nf.loc[("NO_COUNTS", "famX|Gar_words"), "reason"]
    assert nf.loc[("MISSING_JUNCTION", "famY|other"), "followed"] == "not followed" and "plan" in nf.loc[("MISSING_JUNCTION", "famY|other"), "reason"]
    assert nf.loc[("NO_RECORDS", "famX|Gar_words"), "followed"] == "profile only"
    assert out["states"].set_index(["sample", "target"]).result_state[("MISSING_JUNCTION", "famX|Gar_words")] == "NOT_FOUND_JUNCTION_SUPPORTED"


# ------------------------------------------------------------------ added after the verify of version 2 (2026-12-07)
def synthetic(pattern, tile_bp=200):
    """pattern: [(state letter, n tiles)], n = not covered, C = covered, u = no decision (tile without a word).
    Returns (profile, words, counts): one word per tile with a decision."""
    states = [dict(n="not covered", C="covered", u="not testable")[s] for s, m in pattern for _ in range(m)]
    t = np.arange(len(states))
    prof = pd.DataFrame(dict(contig="chrS", tile=t, tile_start0=t * tile_bp, tile_end=(t + 1) * tile_bp, state=states,
                             n_words=[0 if s == "not testable" else 1 for s in states]))
    d = prof[prof.n_words > 0]
    words = pd.DataFrame(dict(contig="chrS", pos0=d.tile_start0.to_numpy() + 50, tile=d.tile.to_numpy()))
    counts = np.where(d.state.to_numpy() == "covered", 5, 0)
    return prof, words, counts


def test_long_covered_stretch_splits_an_interval():
    """100n, 50C, 100n: the 10-kb covered stretch must split (it merged in version 2). 100n, 3C, 100n stays one interval."""
    iv = KF.not_covered_intervals(*synthetic([("C", 5), ("n", 100), ("C", 50), ("n", 100), ("C", 5)]))
    assert len(iv) == 2 and iv.n_tiles_not_covered.tolist() == [100, 100] and (iv.n_tiles_covered_inside == 0).all()
    iv = KF.not_covered_intervals(*synthetic([("C", 5), ("n", 100), ("C", 20), ("n", 100), ("C", 5)]))
    assert len(iv) == 2
    iv = KF.not_covered_intervals(*synthetic([("C", 5), ("n", 100), ("C", 4), ("n", 100), ("C", 5)]))
    assert len(iv) == 2                                                 # 4 covered tiles in a row: over the cap of 3
    iv = KF.not_covered_intervals(*synthetic([("C", 5), ("n", 100), ("C", 3), ("n", 100), ("C", 5)]))
    assert len(iv) == 1 and iv.n_tiles_covered_inside[0] == 3 and iv.longest_covered_run_tiles[0] == 3
    iv = KF.not_covered_intervals(*synthetic([("C", 5), ("n", 100), ("C", 2), ("u", 5), ("C", 2), ("n", 100), ("C", 5)]))
    assert len(iv) == 2                                                 # no-decision tiles do not end a covered run


def test_long_stretch_without_decision_splits_runs_and_intervals():
    """3n, 600 no-decision tiles (120 kb), 3n: no run and no interval (it was one 121-kb interval in version 2).
    6n, 600 u, 6n: two runs / intervals of 6 tiles. A stretch of 10 kb (50 tiles) does not split; 51 tiles do."""
    for f in (KF.not_covered_runs, KF.not_covered_intervals):
        assert len(f(*synthetic([("C", 5), ("n", 3), ("u", 600), ("n", 3), ("C", 5)]))) == 0
        r = f(*synthetic([("C", 5), ("n", 6), ("u", 600), ("n", 6), ("C", 5)]))
        assert len(r) == 2 and r.run_bp.tolist() == [1200, 1200] and (r.tested_tile_density == 1.0).all()
        r = f(*synthetic([("C", 5), ("n", 6), ("u", 50), ("n", 6), ("C", 5)]))
        assert len(r) == 1 and r.longest_stretch_without_decision_bp[0] == 10000 and abs(r.tested_tile_density[0] - 12 / 62) < 1e-9
        assert len(f(*synthetic([("C", 5), ("n", 6), ("u", 51), ("n", 6), ("C", 5)]))) == 2
    iv = KF.not_covered_intervals(*synthetic([("C", 5), ("n", 20), ("C", 4), ("u", 600), ("n", 20), ("C", 5)]))
    assert len(iv) == 2 and iv.run_bp.tolist() == [4000, 4000]


def test_chance_check_flags_short_intervals_of_a_low_depth_fish(world):
    """Mechanism test only. A fish without the planted interval, thinned to a word depth of about 0.23 (far below the
    cohort's 3.5-4.8), gets short intervals; each is flagged not longer than chance at its own flank rate. The exclusion
    list is empty (flank = every tile with a decision). The planted interval of MISSING_JUNCTION is longer than its chance
    length. At half of the cohort depth the flag does NOT fire (verify of version 3): the depth guard covers that case."""
    W, T = world["plan"]["words"], world["plan"]["tiles"]
    rng = np.random.default_rng(20261207)
    low = rng.binomial(world["counts"]["NORMAL"], 0.012)               # word depth about 0.23
    p = KF.tile_profile(W, low, T, 0.23)
    iv = KF.not_covered_intervals(p, W, low)
    assert len(iv) >= 1
    ch = KF.chance_intervals(p, [])
    iv = KF.add_chance_columns(iv, ch)
    assert ch["flank_not_covered_share"] > 0.2 and ch["chance_share_of_draws_with_an_interval"] > 0.5
    assert iv.not_longer_than_chance.all()
    assert KF.chance_intervals(p, [])["chance_interval_bp_p99"] == ch["chance_interval_bp_p99"]            # fixed seed
    out = run(world, {"MISSING_JUNCTION": ("NOT_FOUND", 0.0)})
    m = out["intervals"]
    assert len(m) == 1 and m.at_target[0] and not m.not_longer_than_chance[0] and m.chance_interval_bp_p99[0] < 1000
    assert m.tested_tile_density[0] > 0.9


# ------------------------------------------------------------------ added after the verify of version 3 (2026-12-07)
def test_depth_guard_low_depth_fish_with_a_4kb_interval_is_not_decidable(world):
    """A fish at low depth (flank word mean about 1.9, under 3) with a 4-kb stretch of words not found at the target: the
    interval gets NOT_DECIDABLE_AT_DEPTH, is not given to the junction search, and is logged. The same stretch in the
    fish at full depth is FOLLOWED. The chance flag does not fire in either (the case the guard is for)."""
    W = world["plan"]["words"]
    gap = ((W.pos0 >= 20000) & (W.pos0 < 24000)).to_numpy()
    full = world["counts"]["NORMAL"].copy(); full[gap] = 0
    low = np.random.default_rng(20261207).binomial(world["counts"]["NORMAL"], 0.1); low[gap] = 0
    w = dict(world, counts=dict(world["counts"], LOWDEPTH=low, FULLDEPTH=full), fish=dict(world["fish"], LOWDEPTH=world["fish"]["NORMAL"], FULLDEPTH=world["fish"]["NORMAL"]),
             cd=dict(world["cd"], LOWDEPTH=world["cd"]["NORMAL"] * 0.1, FULLDEPTH=world["cd"]["NORMAL"]))
    out = run(w, {"LOWDEPTH": ("LOW_SIGNAL", 0.1)})
    iv = out["intervals"]
    assert len(iv) == 1 and 3600 <= iv.run_bp[0] <= 4400 and iv.at_target[0]
    assert iv.flank_word_mean[0] < 3 and iv.interval_state[0] == "NOT_DECIDABLE_AT_DEPTH" and "flank word mean" in iv.interval_state_reason[0]
    assert not iv.not_longer_than_chance[0]                                 # the chance flag does not catch it
    assert len(out["junction"]) == 0 and len(out["clip_clusters"]) == 0
    nf = out["not_followed"]
    assert len(nf) == 1 and "NOT_DECIDABLE_AT_DEPTH" in nf.reason[0]
    assert out["states"].result_state.tolist() == ["LOW_SIGNAL"]
    iv = run(w, {"FULLDEPTH": ("LOW_SIGNAL", 0.1)})["intervals"]
    assert len(iv) == 1 and iv.flank_word_mean[0] > 10 and iv.interval_state[0] == "FOLLOWED" and iv.interval_state_reason[0] == ""


def test_depth_guard_keeps_long_intervals_and_flags_low_tested_density():
    prof, words, counts = synthetic([("C", 5), ("n", 6), ("u", 40), ("n", 6), ("C", 5), ("n", 60), ("C", 5)])
    iv = KF.depth_guard(KF.not_covered_intervals(prof, words, counts), 1.9)
    assert iv.run_bp.tolist() == [10400, 12000] and (iv.interval_state == "FOLLOWED").all()          # both >= 10 kb: kept at low depth
    assert iv.low_tested_density.tolist() == [True, False] and abs(iv.tested_tile_density[0] - 12 / 52) < 1e-9
    iv = KF.depth_guard(KF.not_covered_intervals(*synthetic([("C", 5), ("n", 20), ("C", 5)])), 2.99)
    assert iv.interval_state.tolist() == ["NOT_DECIDABLE_AT_DEPTH"]
    iv = KF.depth_guard(KF.not_covered_intervals(*synthetic([("C", 5), ("n", 20), ("C", 5)])), 3.0)
    assert iv.interval_state.tolist() == ["FOLLOWED"]


def test_equal_clips_do_not_depend_on_the_order_of_the_reads():
    """two clip sequences with the same number of reads at one breakpoint: the same one is named in either order"""
    recs = [(0, "chrT", 100, 60, (("M", 50), ("S", 25)), ("A" * 50 + c * 25).encode(), None, "r") for c in "GCGC"]
    a, b = (KF.clip_clusters(x, "chrT", [(0, 1000)]) for x in (recs, recs[::-1]))
    assert len(a) == 1 and a.n_reads[0] == 4 and a.n_reads_same_clip[0] == 2 and a.equals(b) and a.clip_seq[0] == "C" * 25


def test_covered_share_zero_gives_the_strict_runs():
    """max_covered_share=0 = no covered tile inside an interval (was a division by zero)."""
    st = np.array(["covered"] * 6 + ["not covered"] * 6 + ["covered"] + ["not covered"] * 7 + ["covered"] * 6, dtype=object)
    bar = np.zeros(len(st), bool)
    assert KF.interval_segments(st, bar, 5, 0) == [(6, 12), (13, 20)]
    assert KF.interval_segments(st, bar, 5, 0.2) == [(6, 20)]
