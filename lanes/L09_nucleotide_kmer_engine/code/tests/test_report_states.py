"""Planted tests of the default result report (nkmer.report), the LOW label split, the class-level note, the cohort-wide
trigger rule and the generic catalogue path. Synthetic fish only: no read set of a fish is opened."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import nkmer  # noqa: E402
from nkmer import result_state as RS, followup as FU, report as RP, fixture  # noqa: E402

TARGETS = [f"T{i}" for i in range(1, 8)]


def fake_fish(name, depth=12.0, scale=None, seed=1, n_words=600):
    rng = np.random.default_rng(seed)
    scale = scale or {}
    w, n = [], []
    for t in TARGETS:
        w.append(pd.DataFrame(dict(word_class=t, multiplicity=2.0, gc_count=rng.integers(10, 20, n_words))))
        n.append(rng.poisson(2.0 * depth * scale.get(t, 1.0), n_words).astype(float))
    return RS.target_metrics(name, pd.concat(w, ignore_index=True), np.concatenate(n), rng.integers(10, 20, 30000),
                             rng.poisson(depth, 30000).astype(float), rng.poisson(0.002, 10000).astype(float),
                             {t: (10.0, "copy") for t in TARGETS}, sample_checks=dict(C03=True))


def cohort(special, n=10, base=None):
    return pd.concat([fake_fish(f"H{i}", seed=10 + i, scale=base) for i in range(n)]
                     + [fake_fish(k, scale=dict(base or {}, **v), seed=90 + j) for j, (k, v) in enumerate(special.items())], ignore_index=True)


def st(S, sample, target):
    return S[(S["sample"] == sample) & (S.target == target)].iloc[0]


def test_class_low_in_cohort_gets_a_class_note_and_no_per_fish_low_label():
    """T7 is at 0.01 x in every fish (cohort median 0.1 unit): rows above the NEG- floor stay DOSAGE_ESTIMATED with the
    class flag; a fish with no T7 word at all is still NOT_FOUND; the class note names T7 only."""
    M = cohort({"Z": {"T7": 0.0}}, base={"T7": 0.01})
    out = RP.result_report(M)
    S = out["states"]
    t7 = S[S.target == "T7"]
    assert set(t7.result_state[t7["sample"] != "Z"]) == {"DOSAGE_ESTIMATED"}
    assert t7.state_flags.str.contains(RS.CLASS_LOW_FLAG).all()
    assert st(S, "Z", "T7").result_state == "NOT_FOUND"
    cn = out["class_notes"].set_index("target")
    assert cn.class_low_in_cohort["T7"] and not cn.class_low_in_cohort.drop("T7").any()
    assert "low in this cohort" in cn.class_note["T7"] and cn.class_note["T1"] == ""
    legacy = RS.assign_states(M, RS.Params(legacy_low_labels=True))
    assert (legacy.result_state[(legacy.target == "T7") & (legacy["sample"] != "Z")] == "LOW_SIGNAL").all()


def test_under_depth_fish_is_not_testable_only_on_its_low_rows():
    """Decision WL70-state-underdepth-fish: control depth < 5 -> NOT_TESTABLE on the rows that would be low; the other
    rows stay DOSAGE_ESTIMATED with the flag CONTROL_DEPTH_BELOW_FLOOR."""
    M = pd.concat([cohort({}), fake_fish("U", depth=4.0, scale={"T3": 0.0}, seed=7)], ignore_index=True)
    S = RS.assign_states(M)
    assert st(S, "U", "T3").result_state == "NOT_TESTABLE"
    rest = S[(S["sample"] == "U") & (S.target != "T3")]
    assert set(rest.result_state) == {"DOSAGE_ESTIMATED"} and rest.state_flags.str.contains("CONTROL_DEPTH_BELOW_FLOOR").all()


def test_trigger_rule_fewer_than_half_of_the_cohort():
    """2 of 12 fish NOT_FOUND for T3 -> followed; 7 of 12 LOW_SIGNAL for T5 -> class-level, not followed; must-fail side:
    with the rule switched off the 7 rows are followed."""
    sp = {"Z1": {"T3": 0.0}, "Z2": {"T3": 0.0}}
    M = cohort(sp)
    S = RS.assign_states(M)
    S.loc[(S.target == "T5") & S["sample"].isin([f"H{i}" for i in range(7)]), "result_state"] = "LOW_SIGNAL"
    tt = FU.trigger_table(S)
    assert tt[tt.target == "T3"].trigger.all() and len(tt[tt.target == "T3"]) == 2
    t5 = tt[tt.target == "T5"]
    assert len(t5) == 7 and not t5.trigger.any() and t5.trigger_reason.str.contains("at least half").all()
    assert FU.trigger_table(S, max_flagged_share=None).trigger.all()
    one = FU.trigger_table(S[S["sample"] == "Z1"])
    assert one.trigger.all() and (one.trigger_reason == "COHORT_TOO_SMALL_FOR_SHARE_RULE").all()


def test_low_relative_rows_do_not_trigger_but_are_in_the_cc_report():
    M = cohort({"L": {"T3": 0.05}})
    ped = pd.DataFrame(dict(fish_id=[f"H{i}" for i in range(10)] + ["L"], family=["F1"] * 5 + ["F2"] * 6, CC=["CC1"] * 11))
    out = RP.result_report(M, pedigree=ped)
    assert st(out["states"], "L", "T3").result_state == "LOW_RELATIVE_TO_COHORT"
    assert not len(out["triggers"])
    r = out["cc_report"].set_index("sample").loc["L"]
    assert r.broodstock_family == "F2" and r.family_sharing.startswith("F2: 1 of 6 LOW_RELATIVE_TO_COHORT") and r.network_component == "CC1"


def test_report_without_followup_inputs_lists_every_triggered_row_with_the_reason(tmp_path):
    M = cohort({"Z": {"T3": 0.0}})
    out = RP.result_report(M)
    nf = out["not_followed"]
    assert nf[["sample", "target", "followed"]].to_numpy().tolist() == [["Z", "T3", "not followed"]]
    assert "missing runtime dependency" in nf.reason.iloc[0]
    assert len(out["cc_report"]) == 1 and out["cc_report"].family_sharing.iloc[0] == "not in pedigree table"
    paths = RP.write_report(out, str(tmp_path))
    back = pd.read_csv(paths["states"], sep="\t")
    assert len(back) == len(M) and set(back.result_state) <= set(RS.STATES)
    s = out["summary"].set_index("target")
    assert s.NOT_FOUND["T3"] == 1 and s.DOSAGE_ESTIMATED["T3"] == 10
    text = open(paths["states"], encoding="utf-8").read().lower()
    assert "absent" not in text


def test_report_runs_the_followup_by_default_when_the_pass_inputs_are_given(tmp_path):
    """Planted interval whose words are not found + reads over the joint: the report moves the row to
    NOT_FOUND_JUNCTION_SUPPORTED; the 11 other fish are the comparison fish; the family report counts the sharing."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import test_followup as TF
    tmp = str(tmp_path)
    fa, seq = TF.make_reference(tmp)
    tgt = "T3"
    plan = FU.followup_plan(pd.DataFrame([dict(target=tgt, contig="chrT", start0=TF.TARGET[0], end=TF.TARGET[1])]), fa,
                            FU.reference_counter(fa, TF.K, threads=1), pad=14000, k=TF.K)
    M = cohort({"Z": {"T3": 0.0}}, n=3)
    fish = {"Z": TF.reads_of(seq, TF.DEL, True, seed=1), "H0": TF.reads_of(seq, None, seed=3)}
    W = plan["words"].kmer_int.to_numpy(np.uint64)
    counts = {f: FU.count_words_in_records(r, W, TF.K) for f, r in fish.items()}
    cd = {f: TF.DEPTH * (TF.READ - TF.K + 1) / TF.READ for f in fish}
    ped = pd.DataFrame(dict(sample=["Z", "H0", "H1", "H2"], broodstock_family=["F6"] * 4, network_component=["CC5"] * 4))
    out = RP.result_report(M, pedigree=ped, followup=dict(plan=plan, tile_counts=counts, records=fish, control_depth=cd, reference=fa))
    assert st(out["states"], "Z", tgt).result_state == "NOT_FOUND_JUNCTION_SUPPORTED"
    assert len(out["intervals"]) == 1 and out["intervals"].interval_state.iloc[0] == "FOLLOWED"
    r = out["cc_report"].iloc[0]
    assert r.family_sharing.startswith("F6: 1 of 4 NOT_FOUND_JUNCTION_SUPPORTED")
    assert set(RP.write_report(out, tmp)) >= {"states", "intervals", "junction", "cc_report", "class_notes", "parameters"}


def test_generic_catalogue_path_gives_states_for_the_fixture(tmp_path):
    """markers.discover -> count_reads -> metrics_from_catalogue -> assign_states on the synthetic fixture: the rows match
    the levels and groups of estimate_dosage; the planted NEG- sequence gives the NEG- floor; planted groups with a
    positive truth are DOSAGE_ESTIMATED and a copy with truth 0 is not."""
    tmp = str(tmp_path)
    fx = fixture.build_fixture(os.path.join(tmp, "fixture"))
    cache = os.path.join(tmp, "cache")
    cat = nkmer.discover(fx.targets, reference=fx.reference, cache_dir=cache, exclude_fasta=fx.exclude_fasta, exclude_bed=fx.exclude_bed)
    rows, truth = [], {}
    for sample in list(fx.truth)[:2]:
        counts, _ = nkmer.count_reads(cat.markers.kmer_int.to_numpy(), cat.k, lambda s=sample: fixture.simulate_reads(fx, s),
                                      cache_dir=cache, source_id="fixture|" + sample, read_source="full")
        rows.append(RS.metrics_from_catalogue(cat, counts, sample))
        truth.update({(sample, f"{lv}:{g}"): v for (lv, g), v in fx.truth[sample].items()})
    M = pd.concat(rows, ignore_index=True)
    assert {"sample", "target", "level", "group", "dosage_estimate", "NEG_floor_count_p99"} <= set(M.columns)
    assert (M.NEG_n_words > 0).all()
    S = RS.assign_states(M, RS.Params(min_words=10, min_expected_one_unit=5.0, min_other_ok=0), cohort_median={})
    S = S.set_index(["sample", "target"])
    seen = 0
    for key, v in truth.items():
        if key not in S.index or S.n_words_testable[key] < 10:
            continue
        seen += 1
        if v >= 1:
            assert S.result_state[key] == "DOSAGE_ESTIMATED", (key, v, S.loc[key].to_dict())
        elif v == 0:
            assert S.result_state[key] != "DOSAGE_ESTIMATED", (key, S.loc[key].to_dict())
    assert seen >= 4
