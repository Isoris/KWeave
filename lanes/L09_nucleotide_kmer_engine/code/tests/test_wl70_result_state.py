"""Planted tests of the result state (not found / low signal / not testable) and of the junction-word builder
(lane WL70, 2026-12-07). Made-up fish only; no read file."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nkmer import core, result_state as RS  # noqa: E402

TARGETS = [f"T{i}" for i in range(1, 8)]
UNITS = {t: (10.0, "copy") for t in TARGETS}


def fake_fish(name, depth=12.0, scale=None, seed=1, neg_rate=0.002, checks=None, n_words=600):
    """A fish with 7 targets of 10 units (multiplicity 2 per word -> dosage 10 when scale = 1) and Poisson counts."""
    rng = np.random.default_rng(seed)
    scale = scale or {}
    w, n = [], []
    for t in TARGETS:
        gc = rng.integers(10, 20, n_words)
        w.append(pd.DataFrame(dict(word_class=t, multiplicity=2.0, gc_count=gc)))
        n.append(rng.poisson(2.0 * depth * scale.get(t, 1.0), n_words).astype(float))
    cgc = rng.integers(10, 20, 30000)
    cc = rng.poisson(depth, 30000).astype(float)
    neg = rng.poisson(neg_rate, 10000).astype(float)
    return RS.target_metrics(name, pd.concat(w, ignore_index=True), np.concatenate(n), cgc, cc, neg, UNITS,
                             sample_checks=checks or dict(C03=True, C04=True, C05=True, C14=True))


def cohort(extra):
    return pd.concat([fake_fish(f"H{i}", seed=10 + i) for i in range(8)] + extra, ignore_index=True)


def state(S, sample, target):
    return S[(S["sample"] == sample) & (S.target == target)].iloc[0]


def test_POS_healthy_fish_every_target_is_DOSAGE_ESTIMATED():
    S = RS.assign_states(cohort([]))
    assert set(S.result_state) == {"DOSAGE_ESTIMATED"}
    assert ((S.dosage_estimate - 10).abs() < 0.5).all()


def test_POS_zeroed_target_in_a_healthy_fish_is_NOT_FOUND_with_an_upper_bound():
    S = RS.assign_states(cohort([fake_fish("Z", scale={"T3": 0.0}, seed=5)]))
    r = state(S, "Z", "T3")
    assert r.result_state == "NOT_FOUND" and r.count_sum == 0
    assert 0 < r.dosage_upper_bound_95 < 0.01 and "not found: dosage <" in r.result_text      # 3.0 / (600 x 2 x 12) x 10 units
    assert "DEPTH_NOT_AVAILABLE" in r.state_flags and "JUNCTION_WORDS_NOT_COUNTED" in r.state_flags
    assert "absent" not in r.result_text.lower()
    assert set(S[(S["sample"] == "Z") & (S.target != "T3")].result_state) == {"DOSAGE_ESTIMATED"}


def test_POS_depth_agreement_keeps_NOT_FOUND_and_NEG_depth_disagreement_is_NOT_TESTABLE():
    M = cohort([fake_fish("Z", scale={"T3": 0.0}, seed=5)])
    agree = RS.assign_states(M, depth=pd.DataFrame([dict(sample="Z", target="T3", depth_estimate=0.0)]))
    assert state(agree, "Z", "T3").result_state == "NOT_FOUND" and "DEPTH_NOT_AVAILABLE" not in state(agree, "Z", "T3").state_flags
    dis = RS.assign_states(M, depth=pd.DataFrame([dict(sample="Z", target="T3", depth_estimate=6.0)]))
    r = state(dis, "Z", "T3")
    assert r.result_state == "NOT_TESTABLE" and "KMER_AT_FLOOR_DEPTH_ABOVE_CUT" in r.state_flags


@pytest.mark.parametrize("kw,flag", [
    (dict(checks=dict(C03=True, C04=True, C05=True, C14=False)), "SAMPLE_CONTROL_FAILED"),
    (dict(depth=2.0), "CONTROL_DEPTH_BELOW_FLOOR"),
    (dict(scale={"T1": 0.1, "T2": 0.1, "T4": 0.1, "T3": 0.0}), "OTHER_TARGETS_NOT_IN_RANGE"),
])
def test_NEG_zeroed_target_in_a_fish_with_failed_controls_is_NOT_TESTABLE(kw, flag):
    kw.setdefault("scale", {"T3": 0.0})
    S = RS.assign_states(cohort([fake_fish("Z", seed=5, **kw)]))
    r = state(S, "Z", "T3")
    assert r.result_state == "NOT_TESTABLE" and flag in r.state_flags


def test_NEG_too_few_words_or_a_high_NEG_floor_is_NOT_TESTABLE():
    S = RS.assign_states(cohort([]).assign(n_words_testable=50))
    assert set(S.result_state) == {"NOT_TESTABLE"} and S.state_flags.str.contains("FEWER_THAN_100_TESTABLE_WORDS").all()
    S = RS.assign_states(cohort([fake_fish("Z", scale={"T3": 0.0}, seed=5, neg_rate=1.0)]))      # NEG- words seen about once each: floor > 0.25 unit
    r = state(S, "Z", "T3")
    assert r.result_state == "NOT_TESTABLE" and "NEG_FLOOR_NOT_BELOW_LOW_CUT" in r.state_flags


def test_POS_target_at_five_percent_is_low_relative_to_cohort_not_NOT_FOUND():
    """0.5 unit at a cohort median of 10: above 0.25 unit, under 0.25 x the cohort median -> LOW_RELATIVE_TO_COHORT
    (decision WL70-state-low-relative-label); the WL70 v2 label (LOW_SIGNAL) comes back with legacy_low_labels."""
    M = cohort([fake_fish("L", scale={"T3": 0.05}, seed=6)])
    r = state(RS.assign_states(M), "L", "T3")
    assert r.result_state == "LOW_RELATIVE_TO_COHORT" and r.count_sum > r.NEG_floor_count_p99
    assert 0.3 < r.dosage_estimate < 0.7 and r.dosage_over_cohort_median < 0.25
    assert state(RS.assign_states(M, RS.Params(legacy_low_labels=True)), "L", "T3").result_state == "LOW_SIGNAL"


def test_POS_target_under_a_quarter_unit_is_LOW_SIGNAL():
    r = state(RS.assign_states(cohort([fake_fish("L", scale={"T3": 0.01}, seed=6)])), "L", "T3")
    assert r.result_state == "LOW_SIGNAL" and r.count_sum > r.NEG_floor_count_p99 and r.dosage_estimate < 0.25


def test_POS_junction_words_at_control_dosage_give_the_supported_tier_and_NEG_low_junction_does_not():
    M = cohort([fake_fish("Z", scale={"T3": 0.0}, seed=5)])
    rng = np.random.default_rng(3)
    j = RS.junction_row("Z", "T3", rng.poisson(12.0, 21), control_depth=12.0)
    S = RS.assign_states(M, junction=pd.DataFrame([j]))
    r = state(S, "Z", "T3")
    assert r.result_state == "NOT_FOUND_JUNCTION_SUPPORTED" and "junction words at" in r.result_text
    S = RS.assign_states(M, junction=pd.DataFrame([RS.junction_row("Z", "T3", np.zeros(21), 12.0)]))
    r = state(S, "Z", "T3")
    assert r.result_state == "NOT_FOUND" and "JUNCTION_WORDS_COUNTED_NOT_AT_CONTROL_DOSAGE" in r.state_flags
    # junction words never lift a row that is not at the floor
    S = RS.assign_states(M, junction=pd.DataFrame([RS.junction_row("Z", "T1", rng.poisson(12.0, 21), 12.0)]))
    assert state(S, "Z", "T1").result_state == "DOSAGE_ESTIMATED"


def test_junction_word_builder_spans_the_joint_and_drops_reference_words():
    rng = np.random.default_rng(8)
    L, R = ("".join(rng.choice(list("ACGT"), 60)) for _ in range(2))
    d = RS.junction_words(L, R, k=31, min_anchor=5)
    assert len(d) == 31 - 2 * 5 + 1 and (d.left_bases + d.right_bases == 31).all() and d.left_bases.min() == 5 and d.right_bases.min() == 5
    joint = L + R
    assert all(w in joint and joint.index(w) < 60 < joint.index(w) + 31 for w in d.kmer)       # every word crosses the joint
    assert np.array_equal(d.kmer_int.to_numpy(), core.kmers_from_strings(d.kmer.tolist(), 31))
    in_ref = lambda km: np.isin(km, d.kmer_int.to_numpy()[:4])
    assert len(RS.junction_words(L, R, in_reference=in_ref)) == len(d) - 4
    assert len(RS.junction_words(L[:-3] + "NNN", R)) < len(d)                                    # words with N are left out
    with pytest.raises(ValueError):
        RS.junction_words(L[:10], R)


def test_junction_words_from_a_reference_file(tmp_path):
    rng = np.random.default_rng(9)
    seq = "".join(rng.choice(list("ACGT"), 500))
    fa = tmp_path / "ref.fa"
    fa.write_bytes((">c1\n" + seq + "\n").encode())
    (tmp_path / "ref.fa.fai").write_bytes(b"c1\t500\t4\t500\t501\n")
    fai = core.read_fai(str(fa))
    d = RS.junction_words_from_reference(str(fa), fai, "c1", 200, 300)
    assert d.segment.iloc[0] == "c1:200-300" and len(d) == 22
    assert d.kmer.iloc[0] == seq[195:200] + seq[300:326]


def test_poisson_upper_bound_and_NEG_floor():
    assert RS.poisson_upper(0) == pytest.approx(2.9957, abs=1e-3)
    assert RS.neg_floor(np.zeros(1000), 500) == 0.0
    f = RS.neg_floor(np.r_[np.zeros(990), np.ones(10)], 1000, seed=1)
    assert 15 <= f <= 22                                                                         # mean 10, 99th percentile of Binomial(1000, 0.01)
