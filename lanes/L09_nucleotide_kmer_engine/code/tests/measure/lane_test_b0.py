"""Tests of the phase B0 rules (kweave04): pure-noise regression benchmark (fails the suite above 5 %), three-way status,
near_constant, class label, per-original-unit bootstrap weights, independence note, NLR disagreement definition."""
import json
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from kweave_measure import sufficiency as S   # noqa: E402
from kweave_measure import sufficiency2 as S2   # noqa: E402
from kweave_measure import definitions as DF   # noqa: E402
from kweave_measure import sufficiency3 as S3   # noqa: E402

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "kweave_measure", "params", "FROZEN_VALIDATION_DEFINITIONS_WL58_phaseB0_v4.json"), encoding="utf-8") as fh:
    _D = json.load(fh)
CFG = dict(_D["sufficiency"])
CFG.update({k: v for k, v in _D["contrasts"].items() if not isinstance(v, (dict, list))})
NC = _D["B0"]["near_constant"]
NR = _D["B0"]["noise_regression_test"]
G_NLR = np.array([0, 1, 2, 1, 1, 1, 2, 2, 0, 0, 0, 1, 1, 1, 1, 2, 2], float)
F_NLR = np.array([0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3])
RATES = {}


class TestNoiseRegression(unittest.TestCase):
    """Pure-noise false-stabilization benchmark: NLR A18 design, 17 fish, sd 0.1 / 0.15 / 0.3, 500 objects each."""

    def test_pure_noise_false_stabilization_rate_is_at_most_5_percent(self):
        for sd in NR["sd"]:
            Y = np.random.default_rng(20261207 + int(sd * 1000)).normal(1.0, sd, size=(17, NR["objects_per_sd"]))
            r = S3.contrast_split3(Y, G_NLR, F_NLR, np.random.default_rng(7), CFG, NC, n_boot=0)
            stable = float((r["status"] == "STABLE_MEASUREMENT").mean())
            nodet = float((r["status"] == "NO_DETECTABLE_VARIATION").mean())
            lab = float((r["contrast_class"] == S3.CLASS_LABEL["direction consistent"]).mean())
            RATES[sd] = (stable, nodet, lab)
            print(f"\n[noise regression] sd {sd}: STABLE_MEASUREMENT {stable:.4f}, NO_DETECTABLE_VARIATION {nodet:.4f}, class label 'bootstrap direction >= 0.95' on {lab:.4f} of objects")
            self.assertLessEqual(stable, NR["limit"], f"sd {sd}: STABLE_MEASUREMENT on pure noise {stable}")
            self.assertLessEqual(stable + nodet, NR["limit"], f"sd {sd}: any stabilized status on pure noise {stable + nodet}")
            self.assertTrue(set(r["status"]) <= set(S3.STATUS_B0))
            self.assertFalse(((r["status"] == "STABLE_MEASUREMENT") & (r["contrast_class_A1"] == "direction not determined")).any())


class TestThreeWayStatus(unittest.TestCase):
    def test_mapping(self):
        f = S3.status_b0
        self.assertEqual(f("contrast", "EMPIRICALLY_STABILIZED", "direction consistent")[0], "STABLE_MEASUREMENT")
        self.assertEqual(f("contrast", "EMPIRICALLY_STABILIZED", "within tolerance of zero")[0], "NO_DETECTABLE_VARIATION")
        self.assertEqual(f("contrast", "EMPIRICALLY_STABILIZED", "within tolerance of zero", near_const=True)[0], "NON_IDENTIFIABLE")
        self.assertEqual(f("contrast", "INSUFFICIENT_SAMPLING", "direction consistent", near_const=True)[0], "NON_IDENTIFIABLE")
        self.assertEqual(f("contrast", "MODEL_EXTRAPOLATION", "direction not determined")[0], "MODEL_EXTRAPOLATION")
        self.assertEqual(f("value", "EMPIRICALLY_STABILIZED")[0], "STABLE_MEASUREMENT")
        self.assertEqual(f("value", "EMPIRICALLY_STABILIZED", near_const=True)[0], "NON_IDENTIFIABLE")
        self.assertEqual(f("value", "EMPIRICALLY_STABILIZED", near_const=True, no_variation=True, continuous=False)[0], "NO_DETECTABLE_VARIATION")
        self.assertEqual(f("value", "EMPIRICALLY_STABILIZED", near_const=True, continuous=False)[0], "STABLE_MEASUREMENT")
        self.assertEqual(f("discovery", "EMPIRICALLY_STABILIZED", no_variation=True)[0], "NO_DETECTABLE_VARIATION")
        self.assertEqual(f("discovery", "NON_IDENTIFIABLE")[0], "NON_IDENTIFIABLE")
        self.assertNotIn("EMPIRICALLY_STABILIZED", S3.STATUS_B0)

    def test_near_constant_threshold(self):
        x = np.zeros(17)
        x[3] = 0.053                                   # the named case: 16 of 17 informative fish at 0.000
        self.assertTrue(S3.near_constant(x, NC)[0])
        self.assertEqual(S3.near_constant(x, NC)[3], 1)
        x[4] = 0.02                                    # 15 of 17 = 0.882 < 0.90
        self.assertFalse(S3.near_constant(x, NC)[0])
        self.assertFalse(S3.near_constant(np.random.default_rng(0).normal(1, 0.1, 30), NC)[0])
        self.assertTrue(S3.near_constant(np.ones(5), NC)[0])

    def test_near_constant_contrast_is_technical_non_identifiable(self):
        Y = np.random.default_rng(1).normal(1.0, 0.02, size=(17, 3))
        Y[:, 0] = 0.0
        Y[2, 0] = 0.053
        r = S3.contrast_split3(Y, G_NLR, F_NLR, np.random.default_rng(2), CFG, NC, n_boot=0)
        self.assertEqual(r["status_A1"][0], "EMPIRICALLY_STABILIZED")       # the A.1 reading that the brief replaces
        self.assertEqual(r["status"][0], "NON_IDENTIFIABLE")
        self.assertTrue(r["near_constant"][0])
        self.assertEqual(r["status"][1], "NO_DETECTABLE_VARIATION")         # tight null with assessable variance
        self.assertFalse(r["near_constant"][1])

    def test_class_label_is_renamed(self):
        Y = np.random.default_rng(3).normal(1.0, 0.03, size=(17, 2))
        Y[:, 0] += 0.4 * G_NLR
        r = S3.contrast_split3(Y, G_NLR, F_NLR, np.random.default_rng(4), CFG, NC, n_boot=0)
        self.assertEqual(r["contrast_class"][0], "bootstrap direction >= 0.95 (not a test)")
        self.assertEqual(r["status"][0], "STABLE_MEASUREMENT")
        self.assertNotIn("direction consistent", set(r["contrast_class"]))


class TestWeightedBootstrap(unittest.TestCase):
    def test_unit_weights_reproduce_the_unweighted_value_split(self):
        rng = np.random.default_rng(5)
        x = rng.normal(1, 0.2, 30)
        orders = np.argsort(rng.random((1, 200, 30)), axis=-1)
        sizes, ok = S3._weighted_value_ok(x, np.ones((1, 30)), orders, CFG, "dosage")
        ref = [bool(o) for (_, _, _, o) in S2._split_value_ok(x[orders[0]], CFG, "dosage")]
        self.assertEqual(list(ok[0]), ref)

    def test_unit_weights_reproduce_the_unweighted_discovery_split(self):
        rng = np.random.default_rng(6)
        I = rng.random((30, 40)) < 0.4
        orders = S.nested_orders(rng, 30, 100)
        ok = S3._weighted_discovery_ok(I, np.ones(30), orders, CFG, CFG["new_state_rate_max_per_fish"])
        _, ref = S2._split_discovery_ok(I, orders, CFG, CFG["new_state_rate_max_per_fish"])
        self.assertEqual(ok, ref)

    def test_a_duplicated_unit_never_sits_in_both_halves(self):
        # one outlier unit: with draws-as-units (A.1) its copies can sit in A and B and agree; with weights it is in one half only
        x = np.ones(30)
        x[0] = 3.0
        rA1 = S2.value_split(x, np.random.default_rng(8), CFG, "dosage", "fish", n_boot=40)[1]
        rB0 = S3.value_split3(x, np.random.default_rng(8), np.random.default_rng(9), CFG, "dosage", "fish", n_boot=40, nc_cfg=NC)[1]
        self.assertEqual(rA1["status"], rB0["status_A1"])                     # same draws, same A.1 status
        self.assertLessEqual(rB0["bootstrap_share_stabilized"], rA1["bootstrap_share_stabilized"] + 0.15)

    def test_status_is_not_decided_by_the_range(self):
        x = np.random.default_rng(10).normal(1, 0.02, 30)
        a = S3.value_split3(x, np.random.default_rng(11), np.random.default_rng(12), CFG, "dosage", "fish", n_boot=0, nc_cfg=NC)[1]
        b = S3.value_split3(x, np.random.default_rng(11), np.random.default_rng(13), CFG, "dosage", "fish", n_boot=20, nc_cfg=NC)[1]
        self.assertEqual(a["status"], b["status"])
        self.assertEqual(a["status"], "STABLE_MEASUREMENT")
        self.assertGreaterEqual(b["bootstrap_share_stabilized"], 0.9)

    def test_noisy_values_do_not_stabilize_in_the_weighted_range(self):
        x = np.random.default_rng(14).normal(1, 0.6, 30)
        b = S3.value_split3(x, np.random.default_rng(15), np.random.default_rng(16), CFG, "dosage", "fish", n_boot=20, nc_cfg=NC)[1]
        self.assertEqual(b["bootstrap_share_stabilized"], 0.0)
        self.assertNotIn(b["status"], ("STABLE_MEASUREMENT", "NO_DETECTABLE_VARIATION"))

    def test_value_statuses(self):
        z = np.zeros(30)
        z[0] = 0.05
        self.assertEqual(S3.value_split3(z, np.random.default_rng(1), np.random.default_rng(2), CFG, "dosage", "fish", n_boot=0, nc_cfg=NC)[1]["status"], "NON_IDENTIFIABLE")
        f = np.zeros(30)
        self.assertEqual(S3.value_split3(f, np.random.default_rng(1), np.random.default_rng(2), CFG, "frequency", "fish", n_boot=0, nc_cfg=NC)[1]["status"], "NO_DETECTABLE_VARIATION")

    def test_constant_input_stabilizes_in_every_replicate(self):
        # defect of step rule v1 (run 1): a constant indicator failed in the weighted range at small n
        for N in (13, 17, 30):
            s = S3.value_split3(np.zeros(N), np.random.default_rng(N), np.random.default_rng(N + 1), CFG, "frequency", "fish", n_boot=40, nc_cfg=NC)[1]
            self.assertEqual(s["bootstrap_share_stabilized"], 1.0, N)          # share over the assessable replicates
            self.assertGreater(s["bootstrap_replicates_assessable"], 0)

    def test_positive_weight_units_come_first_and_halves_are_disjoint(self):
        rng = np.random.default_rng(3)
        w = S3._weights(rng, 1, 30)[0]
        o = S3._orders_positive_first(rng, w, 50)
        D = int((w > 0).sum())
        self.assertTrue((w[o[:, :D]] > 0).all())
        self.assertTrue(all(len(set(r)) == 30 for r in o))                     # a permutation of the original units: A and B never share a unit

    def test_rare_state_is_not_easier_in_the_weighted_range(self):
        # defect of step rule v2 (run 2): a n-th unit of weight 0 passed the step trivially, so a rare state stabilized earlier
        x = np.zeros(30)
        x[0] = 1.0
        a = S2.value_split(x, np.random.default_rng(21), CFG, "frequency", "fish", n_boot=200)[1]
        b = S3.value_split3(x, np.random.default_rng(21), np.random.default_rng(22), CFG, "frequency", "fish", n_boot=200, nc_cfg=NC)[1]
        self.assertGreaterEqual(b["minimum_n_boot_median"], a["minimum_n_boot_median"] - 1)
        self.assertLessEqual(b["bootstrap_share_stabilized"], a["bootstrap_share_stabilized"] + 0.1)

    def test_discovery_statuses(self):
        I = np.ones((30, 5), bool)
        s = S3.discovery_split3(I, np.random.default_rng(1), np.random.default_rng(2), CFG, "fish", n_boot=5)[1]
        self.assertEqual(s["status"], "NO_DETECTABLE_VARIATION")
        self.assertEqual(s["bootstrap_share_stabilized"], 1.0)


class TestDefinitions(unittest.TestCase):
    def test_independence_note_only_names_primaries_as_primary(self):
        self.assertTrue(DF.independence_note(True, True, False, "copy_k31").startswith("block primary"))
        self.assertTrue(DF.independence_note(False, True, False, "copy_k31").startswith("NOT a block primary"))
        self.assertIn("context", DF.independence_note(True, False, False, "cds_depth_L129"))
        self.assertTrue(DF.independence_note(True, True, True, "x").startswith("NOT automatically independent"))

    def test_nlr_disagreement_text_carries_the_definition(self):
        t = DF.nlr_disagreement_text(111, 569)
        self.assertIn("111 of 569 (19.5 %)", t)
        self.assertIn("junction", t)
        self.assertIn("context", t)


if __name__ == "__main__":
    unittest.main()
