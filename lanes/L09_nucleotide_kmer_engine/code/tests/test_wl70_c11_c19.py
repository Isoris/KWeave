"""Planted tests of the controls C11-C19 (lane WL70, 2026-12-07). Every control has a POS- case (known answer) and a
NEG- case in which the control must FAIL the gate (FAIL_RULE or FAIL_NOT_TESTED). Made-up data only; no read file."""
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import nkmer  # noqa: E402
from nkmer import gate, gate_controls as GC, validation, fixture  # noqa: E402

SHA = "a" * 64
EVID = r"D:\lane\out\table.tsv"


def ledger():
    led = gate.ControlLedger("FISH1", "fam|Gar_words", real_fish=True)
    led.bind_reference(SHA, SHA, "assembly vX")
    for cid in [f"C{i:02d}" for i in range(1, 11)]:
        led.rows[cid] = dict(status="RUN", where=EVID, summary="", reason="", result="REPORTED", n_cells=0, cells="")
    return led


def complete(led, skip=()):
    for cid in [f"C{i:02d}" for i in range(11, 20)]:
        if cid in led.rows or cid in skip:
            continue
        rule = gate.GATE_RULES.get(cid)
        cells = {"parity": [dict(cell="c", recovered=1.0, change=0.0)], "pos_min": [dict(cell="c", value=1.0)]}.get(rule)
        led.run(cid, EVID, "", cells=cells)
    return led


def state_of(led, cid):
    t, fails = gate.gate_table(led)
    return t.set_index("control_id").loc[cid, "gate_state"], t.call_gate.iloc[0]


# ------------------------------------------------------------------------------------------------ C11
def mapq_rows(columns):
    v = {"MAPQ0_included": 100.0, "MAPQ0_excluded": 60.0, "MAPQ20_or_more": 40.0}
    return pd.DataFrame([dict(sample="FISH1", target=t, method="K6-type depth", estimator="e", control_set="cs", min_base_quality="0",
                              duplicates="included", mapq_column=c, estimate=v[c] * f) for t, f in (("A", 1.0), ("B", 2.0)) for c in columns])


def test_C11_POS_three_columns_side_by_side_and_gate_passes():
    w = GC.mapq_side_by_side(mapq_rows(GC.MAPQ_COLUMNS))
    a = w.set_index("target").loc["A"]
    assert (a.MAPQ0_included, a.MAPQ0_excluded, a.MAPQ20_or_more, a.n_columns_present) == (100.0, 60.0, 40.0, 3)
    assert a.ratio_ge20_over_all == pytest.approx(0.4)
    s = GC.mapq_status(w)
    assert s[0] == "RUN"
    led = ledger()
    led.run("C11", EVID, s[1])
    assert state_of(complete(led), "C11") == ("PASS_REPORTED", "PASS")


def test_C11_POS_two_columns_of_kmer_rows_are_a_run_and_the_gate_passes():
    """Author decision WL70-Q2-C11-third-column (8 Dec 2026): for k-mer rows the two columns all records + MAPQ >= 20 are
    enough; nothing is filled into the MAPQ >= 1 column; the summary names the decision. Must-fail sides: one column only,
    and the three-column rule asked for explicitly."""
    r = mapq_rows(("MAPQ0_included", "MAPQ20_or_more")).assign(method="K2-type k-mer")
    w = GC.mapq_side_by_side(r)
    assert w.MAPQ0_excluded.isna().all() and (w.n_columns_present == 2).all()
    s = GC.mapq_status(w)
    assert s[0] == "RUN" and "WL70-Q2-C11-third-column" in s[1] and "2 with the two columns" in s[1]
    led = ledger()
    led.run("C11", EVID, s[1])
    assert state_of(complete(led), "C11") == ("PASS_REPORTED", "PASS")
    one = GC.mapq_status(GC.mapq_side_by_side(r[r.mapq_column == "MAPQ0_included"]))
    assert isinstance(one, GC.NotTested) and "MAPQ20_or_more" in one.reason
    strict = GC.mapq_status(w, required=GC.MAPQ_COLUMNS)
    assert isinstance(strict, GC.NotTested) and "MAPQ0_excluded" in strict.reason
    # a target with a two-column k-mer row and a two-column depth row: the k-mer row carries it; a depth row alone does not
    both = pd.concat([r, mapq_rows(("MAPQ0_included", "MAPQ20_or_more"))], ignore_index=True)
    assert GC.mapq_status(GC.mapq_side_by_side(both))[0] == "RUN"


def test_C11_NEG_two_columns_of_depth_rows_are_not_tested_and_the_gate_fails():
    w = GC.mapq_side_by_side(mapq_rows(("MAPQ0_included", "MAPQ20_or_more")))
    assert (w.n_columns_present == 2).all() and (w.columns_missing == "MAPQ0_excluded").all()
    assert w.MAPQ0_excluded.isna().all()                      # nothing is filled in
    s = GC.mapq_status(w)
    assert isinstance(s, GC.NotTested) and "MAPQ0_excluded" in s.reason and "{missing runtime dependency" in s.reason
    led = ledger()
    led.not_tested("C11", s.reason)
    assert state_of(complete(led), "C11") == ("FAIL_NOT_TESTED", "FAIL")


def test_C11_NEG_one_target_incomplete_is_named_and_bad_input_is_refused():
    r = mapq_rows(GC.MAPQ_COLUMNS)
    r = r[~((r.target == "B") & (r.mapq_column == "MAPQ0_excluded"))]
    w = GC.mapq_side_by_side(r)
    assert GC.mapq_status(w, targets=["A"])[0] == "RUN"
    s = GC.mapq_status(w, targets=["A", "B"])
    assert isinstance(s, GC.NotTested) and "1 of 2" in s.reason
    with pytest.raises(ValueError):
        GC.mapq_side_by_side(mapq_rows(GC.MAPQ_COLUMNS).assign(mapq_column="MAPQ10"))
    with pytest.raises(ValueError):
        GC.mapq_side_by_side(pd.concat([mapq_rows(GC.MAPQ_COLUMNS)] * 2))


# ------------------------------------------------------------------------------------------------ C12
def kd_rows(unit_depth="copy", n_depth=10.0, depth_targets=("A",)):
    k = pd.DataFrame([dict(sample="FISH1", target=t, estimator="ratio_of_sums", estimate=12.0, estimand="k", unit="copy",
                           n_units_reference=10.0, control_set="cs") for t in ("A", "B")])
    d = pd.DataFrame([dict(sample="FISH1", target=t, estimator="depth_x", mapq_policy="MAPQ0_included", estimate=8.0, estimand="d",
                           unit=unit_depth, n_units_reference=n_depth) for t in depth_targets])
    return k, d


def test_C12_POS_one_table_with_ratio_and_difference_no_forced_agreement():
    k, d = kd_rows()
    lg, cp, why = GC.kmer_depth_one_table(k, d, [("ratio_of_sums", "depth_x", "MAPQ0_included")])
    assert set(lg.method_type) == {"K2-type k-mer", "K6-type depth"}
    r = cp.iloc[0]
    assert (r.target, r.kmer, r.depth) == ("A", 12.0, 8.0) and r.ratio_kmer_over_depth == pytest.approx(1.5) and r.difference == pytest.approx(4.0)
    assert list(why) == ["B"] and "{missing runtime dependency}" in why["B"]         # B has no depth row: named, not filled


def test_C12_NEG_unlike_units_are_refused_and_the_gate_fails():
    for kw in (dict(unit_depth="hairpin"), dict(n_depth=11.0)):
        k, d = kd_rows(**kw)
        lg, cp, why = GC.kmer_depth_one_table(k, d, [("ratio_of_sums", "depth_x", "MAPQ0_included")])
        assert not len(cp) and "{definition}" in why["A"]
        led = ledger()
        led.not_tested("C12", why["A"])
        assert state_of(complete(led), "C12") == ("FAIL_NOT_TESTED", "FAIL")
    k, d = kd_rows(depth_targets=())
    lg, cp, why = GC.kmer_depth_one_table(k, d, [])
    assert not len(cp) and set(why) == {"A", "B"}


def test_C12_NEG_zero_over_zero_is_not_a_run_and_an_infinite_ratio_is_flagged():
    k, d = kd_rows()
    k0, d0 = k.assign(estimate=0.0), d.assign(estimate=0.0)
    lg, cp, why = GC.kmer_depth_one_table(k0, d0, [("ratio_of_sums", "depth_x", "MAPQ0_included")])
    assert (cp.pair_flag == "DEPTH_ZERO_KMER_ZERO_NO_RATIO").all() and np.isnan(cp.ratio_kmer_over_depth).all()
    assert "{missing runtime dependency: depth 0}" in why["A"]                    # the row is kept, the control is not run
    led = ledger()
    led.not_tested("C12", why["A"])
    assert state_of(complete(led), "C12") == ("FAIL_NOT_TESTED", "FAIL")
    lg, cp, why = GC.kmer_depth_one_table(k, d0, [("ratio_of_sums", "depth_x", "MAPQ0_included")])
    assert (cp.pair_flag == "DEPTH_ZERO_RATIO_INFINITE").all() and "A" not in why  # k-mer > 0, depth 0: reported with a flag
    lg, cp, why = GC.kmer_depth_one_table(k, d, [("ratio_of_sums", "depth_x", "MAPQ0_included")])
    assert (cp.pair_flag == "").all() and "MAPQ column only" in cp.pair_matching.iloc[0]


# ------------------------------------------------------------------------------------------------ C13
def test_C13_scope_full_decode_rows_are_not_tested_by_definition_and_allow_listed_through_the_engine():
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "pilot"))
    import wl70_gate_c11_c19 as drv
    from nkmer.settings import Settings
    led = ledger()
    led.not_tested("C13", drv.C13_REASON)
    led.not_tested("C19", "no long reads exist for this fish {missing runtime dependency}")
    complete(led)
    assert "{definition}: parity applies to region-mode rows" in led.rows["C13"]["reason"]
    assert state_of(led, "C13") == ("FAIL_NOT_TESTED", "FAIL")                    # engine default: empty allow-list
    t, fails = gate.gate_table(led, settings=Settings(gate_allow_not_tested=dict(drv.ALLOW)))
    st = t.set_index("control_id")
    assert (st.loc["C13", "gate_state"], st.loc["C19", "gate_state"], t.call_gate.iloc[0]) == ("ALLOWED_NOT_TESTED", "ALLOWED_NOT_TESTED", "PASS")
    assert "WL70-Q3-C13-scope" in st.loc["C13", "allowed_not_tested_reason"] and "WL70-Q4a-C19-allowlist" in st.loc["C19", "allowed_not_tested_reason"]
    assert set(drv.ALLOW) == {"C13", "C19"}                                       # C11 is not allow-listed: since 8 Dec it is a RUN with two k-mer columns (WL70-Q2 answered)


def test_C13_NEG_an_allow_list_never_forgives_a_failed_rule():
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "pilot"))
    import wl70_gate_c11_c19 as drv
    led = ledger()
    led.run("C13", EVID, "", cells=GC.parity_cells(parity(loss=0.02)))
    complete(led)
    t, fails = gate.gate_table(led, allow_not_tested=drv.ALLOW)
    assert t.set_index("control_id").loc["C13", "gate_state"] == "FAIL_RULE" and t.call_gate.iloc[0] == "FAIL"
    src = open(os.path.join(os.path.dirname(HERE), "pilot", "wl70_gate_c11_c19.py"), encoding="utf-8").read()
    assert '"FAIL_RULE") &' not in src and "np.char.startswith" not in src        # no gate rule outside the engine


def parity(loss=0.0, gain=0):
    rng = np.random.default_rng(5)
    cls = np.array(["hairpin"] * 300 + ["spacer"] * 700)
    full = rng.poisson(20, 1000).astype(float)
    reg = full.copy()
    sp = np.flatnonzero(cls == "spacer")
    lose = sp[: int(round(loss * sp.size))]
    reg[lose] = 0
    if gain:
        reg[0] += gain
    est = lambda c: {"units": 100 * c[cls == "spacer"].sum() / full[cls == "hairpin"].sum()}
    return validation.region_parity(cls, full, reg, region_unmapped_counts=reg, estimator=est, sample="FISH1")


def test_C13_POS_identical_stores_pass_every_cell():
    cells = GC.parity_cells(parity())
    assert len(cells) == 3 and all(c["recovered"] == 1.0 and c["change"] == 0.0 for c in cells)
    led = ledger()
    led.run("C13", EVID, "", cells=cells)
    assert state_of(complete(led), "C13") == ("PASS", "PASS")


def test_C13_NEG_two_percent_loss_in_one_class_fails_the_rule():
    cells = GC.parity_cells(parity(loss=0.02))
    by = {c["cell"]: c for c in cells}
    assert by["regions+unmapped|word_class|hairpin"]["recovered"] == 1.0
    assert by["regions+unmapped|word_class|spacer"]["recovered"] < 0.99
    led = ledger()
    led.run("C13", EVID, "", cells=cells)
    assert state_of(complete(led), "C13") == ("FAIL_RULE", "FAIL")
    assert "hairpin: recovered 1.0000" in led.rows["C13"]["cells"] and "FAIL" in led.rows["C13"]["cells"]


def test_C13_NEG_a_gain_never_passes():
    cells = GC.parity_cells(parity(gain=1))
    assert np.isnan({c["cell"]: c for c in cells}["regions+unmapped|word_class|hairpin"]["recovered"])
    led = ledger()
    led.run("C13", EVID, "", cells=cells)
    assert state_of(complete(led), "C13")[0] == "FAIL_RULE"


# ------------------------------------------------------------------------------------------------ C14
def control_counts(n=60000, depth=12.0, heavy=False, seed=3):
    rng = np.random.default_rng(seed)
    gc = rng.integers(8, 22, n)
    lam = depth * (1 + 0.03 * (gc - 15))                       # a GC effect the model has to follow
    c = rng.poisson(lam).astype(float)
    if heavy:
        c = c * rng.lognormal(0, 2.0, n)                       # planted: counts that do not behave like single-copy words
    return gc, c


def test_C14_tolerance_is_the_fixture_constant_and_the_sensitivity_is_stated():
    assert GC.SPIKE_REL_TOL is fixture.DOSAGE_REL_TOL or GC.SPIKE_REL_TOL == fixture.DOSAGE_REL_TOL
    assert "DOSAGE_REL_TOL" in open(GC.__file__, encoding="utf-8").read().split("SPIKE_REL_TOL =")[1].splitlines()[0]
    gc, c = control_counts(n=20000)
    cells, tab = GC.composite_spike_cells(gc, c, control_set="cs", n_rep=3, copy_numbers=(1,))
    assert "does NOT detect a bias of 10 % or less" in tab.sensitivity.iloc[0]


def test_C14_POS_planted_copy_numbers_are_recovered_in_every_cell():
    gc, c = control_counts()
    cells, tab = GC.composite_spike_cells(gc, c, control_set="cs", sample="FISH1", n_rep=10)
    assert [x["cell"] for x in cells] == [f"cs|POS-spike_x{n}" for n in GC.SPIKE_COPY_NUMBERS]
    assert (tab.share_within_tolerance == 1.0).all()
    assert ((tab.recovered_ratio_median - 1).abs() < 0.03).all()          # estimate / planted copy number
    led = ledger()
    led.run("C14", EVID, "POS- composite spikes from this fish's control-word counts", cells=cells)
    assert state_of(complete(led), "C14") == ("PASS", "PASS")


def test_C14_NEG_overdispersed_counts_fail_the_low_copy_cells():
    gc, c = control_counts(heavy=True)
    cells, tab = GC.composite_spike_cells(gc, c, control_set="cs", sample="FISH1", n_rep=10)
    assert tab.set_index("copy_number_planted").loc[1, "share_within_tolerance"] < gate.POS_MIN
    led = ledger()
    led.run("C14", EVID, "POS- composite spikes from this fish's control-word counts", cells=cells)
    assert state_of(complete(led), "C14") == ("FAIL_RULE", "FAIL")


def test_C14_NEG_one_cell_under_the_minimum_fails_alone_and_fixture_results_stay_refused():
    led = ledger()
    led.run("C14", EVID, "", cells=[dict(cell="x1", value=1.0), dict(cell="x2", value=0.79)])
    assert state_of(complete(led), "C14") == ("FAIL_RULE", "FAIL")        # never pooled
    with pytest.raises(gate.ControlGateError):
        ledger().run("C14", EVID, "synthetic spikes of the fixture", cells=[dict(cell="x", value=1.0)])
    with pytest.raises(gate.ControlGateError):
        ledger().run("C14", EVID, "")                                      # no cells, no PASS


def test_C14_groups_are_held_out_whole_and_too_few_words_is_not_tested():
    gc, c = control_counts(n=20000)
    groups = np.repeat(np.arange(2000), 10)
    cells, tab = GC.composite_spike_cells(gc, c, groups, control_set="cs", n_rep=5, copy_numbers=(1, 10))
    assert tab.n_pool_words.iloc[0] % 10 == 0 and (tab.share_within_tolerance >= 0.8).all()
    nt, tab = GC.composite_spike_cells(gc[:30], c[:30], control_set="cs")
    assert isinstance(nt, GC.NotTested) and "{missing runtime dependency" in nt.reason


# ------------------------------------------------------------------------------------------------ C15-C17
@pytest.fixture(scope="module")
def cats():
    tmp = tempfile.mkdtemp(prefix="wl70_tests_")
    fx = fixture.build_fixture(os.path.join(tmp, "fixture"))
    cat = nkmer.discover(fx.targets, reference=fx.reference, cache_dir=os.path.join(tmp, "cache"), exclude_fasta=fx.exclude_fasta,
                         exclude_bed=fx.exclude_bed)
    cat.write(os.path.join(tmp, "panel"), occurrences=False)
    stored = GC.StoredCatalogue.from_dir(os.path.join(tmp, "panel"), level_order=cat.levels)
    return cat, stored


def test_C15_POS_stored_catalogue_gives_the_engine_table(cats):
    cat, stored = cats
    for level in ("subfamily", "family"):
        a = validation.leave_copy_out(cat, level)
        b = GC.leave_copy_out_table(stored, level)
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b[a.columns].reset_index(drop=True))
        assert ((b.share_of_copy_words_in_another_copy >= 0) & (b.share_of_copy_words_in_another_copy <= 1)).all()
    fam = GC.leave_copy_out_table(stored, "family").set_index("held_out_copy")
    assert not fam.loc["G3", "correct"]                       # NEG-: the divergent copy is not recovered by its family
    assert GC.holdout_status(fam.reset_index(), "leave-copy-out")[0] == "RUN"
    assert (GC.leave_copy_out_table(stored, "family").scope_note == "").all()   # several families: assignment is not trivial


def test_C16_C17_POS_stored_catalogue_gives_the_engine_tables(cats):
    cat, stored = cats
    a = validation.leave_group_out(cat, "family", fraction=0.34, reps=2, seed=3)
    b = GC.leave_group_out_table(stored, "family", fraction=0.34, reps=2, seed=3)
    cols = [c for c in a.columns if c != "seconds_per_holdout_set"]
    pd.testing.assert_frame_equal(a[cols], b[cols])
    a = validation.leave_lineage_out(cat, "family", "subfamily")
    b = GC.leave_lineage_out_table(stored, "family", "subfamily")
    pd.testing.assert_frame_equal(a[cols], b[cols])
    gone = b[b.n_remaining == 0]
    assert len(gone) and gone.dosage_recovery_ratio.isna().all()          # a group that cannot be rebuilt gets no number


def small_tables(n_copies=3):
    """Family F: copies c1..cn, each in two segments; word w_all in every copy, w_i private."""
    t, inc, words = [], [], ["W_ALL"]
    for i in range(1, n_copies + 1):
        for s in (0, 1):
            t.append({"target_id": f"F|{'Gar' if i < 3 else 'Mac'}|c{i}|seg{s}", "target_type": "gene", "target_class": "F", "contig": "LG1" if i < 3 else "LG2",
                      "level:family": "F", "level:copy": f"F|{'Gar' if i < 3 else 'Mac'}|c{i}"})
            inc.append(dict(kmer="W_ALL", target_id=t[-1]["target_id"], count=1))
        words.append(f"W_{i}")
        inc.append(dict(kmer=f"W_{i}", target_id=t[-1]["target_id"], count=2))
    return pd.DataFrame(dict(kmer=words, status="ACCEPT")), pd.DataFrame(inc), pd.DataFrame(t)


def test_C15_segments_are_summed_into_copies():
    m, inc, t = small_tables()
    cat = GC.StoredCatalogue(m, inc, t, unit_level="copy", extra_levels={"lineage": lambda i, r: i.split("|")[1]},
                             level_order=("family", "lineage", "copy"))
    assert [c.target_id for c in cat.carriers] == ["F|Gar|c1", "F|Gar|c2", "F|Mac|c3"]
    a = cat._arrays
    assert a["inc_c"][a["inc_m"] == 0].tolist() == [2, 2, 2]              # W_ALL: two segments of each copy summed
    d = GC.leave_copy_out_table(cat, "family")
    assert len(d) == 3 and d.correct.all() and (d.n_ACCEPT_SHARED_words_of_copy == 2).all()
    assert (d.share_of_copy_words_in_another_copy == 0.5).all()
    assert d.scope_note.str.contains("COVERAGE").all()                           # one family: coverage only, not specificity
    lin = GC.leave_lineage_out_table(cat, "family", "lineage").set_index("holdout")
    assert lin.loc["lineage=Mac", "n_left_out"] == 1 and lin.loc["lineage=Mac", "recall_core_mean"] == 1.0
    with pytest.raises(ValueError):
        GC.StoredCatalogue(m, pd.concat([inc, pd.DataFrame([dict(kmer="W_ALL", target_id="unknown", count=1)])]), t, unit_level="copy")


def test_C15_C16_C17_NEG_no_holdout_set_is_not_tested_and_the_gate_fails():
    m, inc, t = small_tables(n_copies=1)
    cat = GC.StoredCatalogue(m, inc, t, unit_level="copy", level_order=("family", "copy"))
    d = GC.leave_copy_out_table(cat, "family")                 # one copy only: nothing can be left out
    assert not len(d)
    for cid, what in (("C15", "leave-copy-out"), ("C16", "leave-group-out"), ("C17", "leave-lineage-out")):
        s = GC.holdout_status(d, what)
        assert isinstance(s, GC.NotTested)
        led = ledger()
        led.not_tested(cid, s.reason)
        assert state_of(complete(led), cid) == ("FAIL_NOT_TESTED", "FAIL")


# ------------------------------------------------------------------------------------------------ C18
def roles():
    return pd.DataFrame(dict(word_class=["P"] * 5 + ["CTL"] * 3, role=["family_panel"] * 5 + ["control"] * 3))


def record_sets(**over):
    s = {"P": dict(role="family_panel", exclusion_mask="none applied", n_words_recorded=5,
                   filters=[dict(filter="status ACCEPT", source="manifest.json", n_in=9, n_kept=5)]),
         "CTL": dict(role="control", exclusion_mask=r"D:\mask.bed", n_words_recorded=3,
                     filters=[dict(filter="count 1", source="manifest.json", n_in=4, n_kept=3)])}
    for k, v in over.items():
        if v is None:
            s.pop(k)
        else:
            s[k] = dict(s[k], **v)
    return s


def test_C18_POS_every_word_set_recorded():
    rec = GC.filter_record(roles(), record_sets())
    assert (rec.record_state == "RECORDED").all()
    s = GC.check_filter_record(rec, ["P", "CTL"])
    assert s[0] == "RUN" and "'none applied' for 1" in s[1]
    led = ledger()
    led.run("C18", EVID, s[1])
    assert state_of(complete(led), "C18") == ("PASS_REPORTED", "PASS")


@pytest.mark.parametrize("over,flag", [
    (dict(CTL=None), "NO_RECORD"),
    (dict(CTL=dict(n_words_recorded=4)), "WORD_COUNT_DIFFERS_FROM_RECORD"),
    (dict(P=dict(exclusion_mask="")), "EXCLUSION_MASK_NOT_STATED"),
    (dict(P=dict(filters=[dict(filter="status ACCEPT", source="", n_in=9, n_kept=5)])), "FILTER_OR_SOURCE_NOT_NAMED"),
    (dict(P=dict(filters=[])), "FILTER_OR_SOURCE_NOT_NAMED"),
])
def test_C18_NEG_incomplete_record_is_not_tested_and_the_gate_fails(over, flag):
    rec = GC.filter_record(roles(), record_sets(**over))
    assert flag in set(rec.record_state)
    s = GC.check_filter_record(rec, ["P", "CTL"])
    assert isinstance(s, GC.NotTested) and flag in s.reason
    led = ledger()
    led.not_tested("C18", s.reason)
    assert state_of(complete(led), "C18") == ("FAIL_NOT_TESTED", "FAIL")


# ------------------------------------------------------------------------------------------------ C19
PILOT = os.path.join(os.path.dirname(HERE), "pilot")


def test_C19_NEG_not_tested_fails_the_gate_unless_the_author_allow_lists_it():
    led = ledger()
    led.not_tested("C19", "no long reads exist for this fish {missing runtime dependency}")
    complete(led)
    assert state_of(led, "C19") == ("FAIL_NOT_TESTED", "FAIL")
    t, fails = gate.gate_table(led, allow_not_tested={"C19": "author: no long reads for cohort fish"})
    assert t.set_index("control_id").loc["C19", "gate_state"] == "ALLOWED_NOT_TESTED" and t.call_gate.iloc[0] == "PASS"
    with pytest.raises(gate.ControlGateError):
        ledger().not_tested("C19", "")


def test_C19_NEG_read_pass_is_refused_without_go_and_without_the_author_file():
    sys.path.insert(0, PILOT)
    import c19_f1_longread_pass as c19
    r = subprocess.run([sys.executable, "-B", os.path.join(PILOT, "c19_f1_longread_pass.py"), "count", "--tech", "hifi"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "REFUSED" in (r.stderr + r.stdout)
    with pytest.raises(SystemExit):
        c19.refuse_unless_go(True, go_file=os.path.join(tempfile.gettempdir(), "no_such_go_file_wl70.txt"))


def _c19_reads():
    from nkmer import core
    rng = np.random.default_rng(2)
    w1, w2 = ("".join(rng.choice(list("ACGT"), 31)) for _ in range(2))
    filler = "".join(rng.choice(list("ACGT"), 200))
    reads = [filler + w1 + filler] * 7 + [core.revcomp(w2) + filler] * 3 + [filler] * 5
    order = np.random.default_rng(4).permutation(len(reads))
    reads = [reads[i] for i in order]
    words = np.unique(core.kmers_from_strings([w1, w2], 31))
    want = dict(zip(core.kmers_from_strings([w1, w2], 31).tolist(), (7, 3)))
    return reads, words, [want[int(k)] for k in words]


def test_C19_POS_count_stream_counts_planted_words_and_writes_a_checkpoint(tmp_path):
    sys.path.insert(0, PILOT)
    import c19_f1_longread_pass as c19
    reads, words, want = _c19_reads()
    total, st = c19.count_stream(words, reads, str(tmp_path), "hifi", checkpoint_reads=4, log=lambda *a: None)
    assert [int(x) for x in total] == want and st["reads"] == 15 and st["resumed_from_reads"] == 0
    assert np.array_equal(np.load(os.path.join(str(tmp_path), "counts_hifi.npy")), total)


def test_C19_POS_a_stopped_pass_resumes_and_equals_the_uninterrupted_pass(tmp_path):
    sys.path.insert(0, PILOT)
    import c19_f1_longread_pass as c19
    reads, words, want = _c19_reads()
    part, st1 = c19.count_stream(words, reads, str(tmp_path), "hifi", checkpoint_reads=4, max_reads=6, log=lambda *a: None)
    assert st1["reads"] == 6 and 0 < int(part.sum()) < sum(want)                 # stopped inside the stream
    total, st2 = c19.count_stream(words, reads, str(tmp_path), "hifi", checkpoint_reads=4, log=lambda *a: None)
    assert st2["resumed_from_reads"] == 6 and st2["reads"] == 15
    assert [int(x) for x in total] == want                                        # no read counted twice, none lost
    again, st3 = c19.count_stream(words, reads, str(tmp_path), "hifi", log=lambda *a: None)   # a finished pass: nothing is added
    assert [int(x) for x in again] == want and st3["resumed_from_reads"] == 15
    fresh, st4 = c19.count_stream(words, reads, str(tmp_path), "hifi", log=lambda *a: None, resume=False)
    assert [int(x) for x in fresh] == want and st4["resumed_from_reads"] == 0


def test_C19_NEG_resume_refuses_a_checkpoint_that_does_not_agree(tmp_path):
    sys.path.insert(0, PILOT)
    import c19_f1_longread_pass as c19
    reads, words, want = _c19_reads()
    d = str(tmp_path)
    c19.count_stream(words, reads, d, "hifi", checkpoint_reads=4, max_reads=6, log=lambda *a: None)
    c = np.load(os.path.join(d, "counts_hifi.npy"))
    c[0] += 1
    np.save(os.path.join(d, "counts_hifi.npy"), c)                                # counts changed after the state was written
    with pytest.raises(c19.CheckpointError):
        c19.count_stream(words, reads, d, "hifi", log=lambda *a: None)
    d2 = os.path.join(d, "other_stream")
    c19.count_stream(words, reads, d2, "hifi", checkpoint_reads=4, max_reads=6, log=lambda *a: None)
    with pytest.raises(c19.CheckpointError):                                     # another read file: the skipped bases differ
        c19.count_stream(words, [r + "A" for r in reads], d2, "hifi", log=lambda *a: None)
    with pytest.raises(c19.CheckpointError):                                     # another word list
        c19.count_stream(words[:1], reads, d2, "hifi", log=lambda *a: None)
    os.remove(os.path.join(d2, "STATE_hifi.json"))
    with pytest.raises(c19.CheckpointError):                                     # half a checkpoint
        c19.count_stream(words, reads, d2, "hifi", log=lambda *a: None)


# ------------------------------------------------------------------------------------------------ the gate as a whole
def test_gate_POS_all_controls_with_evidence_pass_and_NEG_missing_control_fails():
    led = complete(ledger())
    t, fails = gate.gate_table(led)
    assert not fails and set(t.gate_state) <= {"PASS", "PASS_REPORTED"}
    led2 = complete(ledger(), skip=("C16",))
    assert state_of(led2, "C16") == ("FAIL_MISSING", "FAIL")
