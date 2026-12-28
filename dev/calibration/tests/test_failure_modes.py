"""Tests of dev/calibration/failure_modes.py (failure-mode census over the low calls). Synthetic cells only.
POS- = planted primary cause, NEG- = must refuse. Run from the repository folder:
  python -B -m unittest discover -s dev/calibration/tests -t dev/calibration/tests -p "test_failure_modes.py"   (< 30 s)
"""
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # <repo>/dev
from calibration import failure_modes as FM, reasons as R  # noqa: E402


def cell(**kw):
    """One row: D2 evidence with neutral defaults (UNRESOLVED_MECHANISM) + neutral FM evidence (FM06_NONE)."""
    base = dict(fish_id="CGA001", target_id="NWP:0000001", copy_id="Gar:LOC1", cluster_id="OG1|Gar|C_gar_LG01|1",
                found=0.05, dosage=0.10, pattern_class="unresolved_heterogeneous", mac_recovery="not_recovered",
                depth_class="intermediate", inheritance="not_testable", fish_quality_flag="ok", locus_vs_fish="locus_effect",
                deletion_support="no_call", a2_support="supported", c2_support="supported", copy_low_fish=10.0,
                a3_p_low_ctrl=1e-6, a3_p_low_sampling=1e-8, a2_expected_low_upper95_per_cell=1e-4, unique_word_share=0.9,
                c2_p_ge1_technical=0.1, d1_correspondence_state="not_available",
                annotation_class="model", f1_model_flags="none", rna_join="no", gap_class="none", chrom_end_class="none",
                sd_class="none", arrangement_class="not_linked", inv_boundary_class="none",
                inv_name="NA", karyotype_gt="NA", gap_distance_bp=500000, end_distance_bp=1000000)
    base.update(kw)
    return base


def frame(rows):
    df = pd.DataFrame(rows)
    df["fish_id"] = ["CGA%03d" % i for i in range(len(df))]
    return df


PLANTED = [
    ("FM05_S01", cell(deletion_support="supported_hom", annotation_class="interval_no_model")),
    ("FM05_ARR", cell(arrangement_class="linked_low_class", unique_word_share=0.3)),
    ("FM04_GAP", cell(gap_class="gap_inside", gap_distance_bp=0)),
    ("FM02_S02", cell(pattern_class="b_subset_regions", inheritance="yes", f1_model_flags="P")),
    ("FM06_S03", cell(a2_support="insufficient", annotation_class="interval_no_model")),
    ("FM06_S04", cell(fish_quality_flag="coverage_problem", pattern_class="a_proportional_reduced")),
    ("FM01_NOMODEL", cell(annotation_class="interval_no_model", unique_word_share=0.3)),
    ("FM01_MODEL", cell(f1_model_flags="A|O", unique_word_share=0.3)),
    ("FM04_END", cell(chrom_end_class="end_50kb", end_distance_bp=1000)),
    ("FM04_SD", cell(sd_class="sd98_10kb", unique_word_share=0.3)),
    ("FM03_S05", cell(unique_word_share=0.3)),
    ("FM02_R06R07", cell(pattern_class="a_uniform_near_zero", depth_class="unique_reads_present")),
    ("FM05_R05", cell(pattern_class="a_uniform_near_zero", depth_class="reads_missing")),
    ("FM06_NONE", cell()),
]


class TestFailureModes(unittest.TestCase):
    def setUp(self):
        self.df = frame([c for _, c in PLANTED])
        self.per, self.fired = FM.classify(self.df)

    def test_pos_planted_primary_rule(self):
        got = list(self.per.rule_id)
        self.assertEqual(got, [k for k, _ in PLANTED])
        by = {r["id"]: r["mode"] for r in FM.ALL_RULES}
        self.assertEqual(list(self.per.primary_mode), [by[k] for k, _ in PLANTED])

    def test_every_primary_rule_planted(self):
        self.assertEqual({k for k, _ in PLANTED}, {r["id"] for r in FM.PRIMARY_RULES} | {"FM06_NONE"})

    def test_contributing_keeps_lower_precedence_causes(self):
        c = self.per.contributing_modes.tolist()
        self.assertTrue(c[0].startswith("FM05") and "FM01" in c[0].split(";"))      # deletion + no model
        self.assertIn("FM03", c[1].split(";"))                                        # arrangement + paralogue
        self.assertIn("FM01", c[3].split(";"))                                        # diverged inherited + partial model
        self.assertEqual(c[-1], "FM06")

    def test_fm06_carries_reasons(self):
        last = self.per.iloc[-1]
        self.assertIn("per_base_mappability_not_read", last.missing_evidence)
        self.assertIn("B2_inheritance_not_testable", last.missing_evidence)
        self.assertIn("mechanism_state=UNRESOLVED_MECHANISM", last.evidence)

    def test_mechanism_layer_reused(self):
        self.assertEqual(self.per.mechanism_state.iloc[0], "DELETION_SUPPORTED")
        self.assertEqual(self.per.mechanism_state.iloc[10], "PARALOGUE_AMBIGUOUS")

    def test_neg_vocabulary_refused(self):
        for col, bad in [("annotation_class", "no_gene"), ("f1_model_flags", "A|Q"), ("gap_class", "gap"),
                         ("pattern_class", "missing")]:
            df = self.df.copy()
            df.loc[0, col] = bad
            with self.assertRaises(ValueError):
                FM.classify(df)
        df = self.df.drop(columns=["sd_class"])
        with self.assertRaises(ValueError):
            FM.classify(df)

    def test_schema_exact(self):
        self.assertEqual(list(self.per.columns), ["tool", "unit_id", "unit_type", "primary_mode", "contributing_modes", "rule_id",
                                                  "evidence", "missing_evidence", "error_components", "mechanism_state"])
        cen = FM.census(self.per)
        self.assertEqual(list(cen.columns), ["tool", "mode", "label", "n", "share_pct", "note"])
        nul, _ = FM.null(self.df, B=20)
        self.assertEqual(list(nul.columns), ["tool", "mode", "observed_n", "null_mean", "null_p95", "B", "seed"])
        rec = FM.recommendation(cen)
        self.assertEqual(list(rec.columns), ["tool", "dominant_mode", "share_pct", "benchmark", "control_tier", "status"])

    def test_census_counts_and_note(self):
        cen = FM.census(self.per)
        modes = cen[cen["mode"] != "TOTAL"]
        self.assertEqual(int(modes.n.sum()), len(self.df))
        self.assertAlmostEqual(float(modes.share_pct.sum()), 100.0, delta=0.3)
        tot = cen[cen["mode"] == "TOTAL"].iloc[0]
        self.assertEqual(int(tot.n), len(self.df))
        self.assertIn("multiple contributing causes", tot.note)

    def test_null_reproducible_and_seeded(self):
        a, _ = FM.null(self.df, B=20, seed=FM.SEED)
        b, _ = FM.null(self.df, B=20, seed=FM.SEED)
        pd.testing.assert_frame_equal(a, b)
        self.assertTrue((a.seed == 20261222).all() and (a.B == 20).all())

    def test_null_detects_planted_joint_signal(self):
        # 200 cells: the 50 no-model cells are exactly the 50 cells with a technical fish flag; permutation breaks the link
        rows = [cell(annotation_class="interval_no_model", fish_quality_flag="coverage_problem", pattern_class="a_proportional_reduced")
                for _ in range(50)] + [cell() for _ in range(150)]
        df = frame(rows)
        nul, _ = FM.null(df, B=50)
        fm01 = nul.set_index("mode").loc["FM01"]
        self.assertEqual(int(fm01.observed_n), 0)          # technical first: observed FM01 = 0
        self.assertGreater(float(fm01.null_mean), 20)       # by chance most no-model cells lose the technical flag

    def test_recommendation_maps_benchmarks(self):
        cen = FM.census(self.per)
        rec = FM.recommendation(cen).set_index("dominant_mode")
        self.assertFalse(rec.status.str.contains("ORDER_DEPENDENT").any())
        self.assertIn("annotation-independent recovery", rec.loc["FM01", "benchmark"])
        self.assertIn("divergence-onset", rec.loc["FM02", "benchmark"])
        self.assertIn("correspondence discrimination", rec.loc["FM03", "benchmark"])
        self.assertIn("mappability", rec.loc["FM04", "benchmark"])
        self.assertIn("breakpoint", rec.loc["FM05", "benchmark"])
        self.assertIn("pairwise copy identity", rec.loc["FM06", "benchmark"])
        self.assertTrue(set(rec.control_tier) <= {"C1", "C2", "C3", "C4", "C5"})

    def test_rules_table_matches_code(self):
        T = FM.rules_table()
        prim = T[T.role == "primary"]
        self.assertEqual(list(prim.rule_id), [r["id"] for r in FM.PRIMARY_RULES] + ["FM06_NONE"])
        self.assertEqual(list(prim.precedence), list(range(1, len(prim) + 1)))
        self.assertTrue(T.error_components.str.match(r"^E0[1-8](;E0[1-8])*$").all())
        self.assertTrue(set(T["mode"]) <= set(FM.MODES))

    def test_wording_guard(self):
        for col in ["evidence", "missing_evidence", "contributing_modes"]:
            R.check_wording(self.per[col])
        R.check_wording(FM.rules_table().condition)
        with self.assertRaises(ValueError):
            R.check_wording(pd.Series(["copy absent"]))

    def test_interval_distance(self):
        d = FM._interval_distance(np.array([100, 500, 1000]), np.array([200, 600, 1100]), np.array([150, 700]), np.array([160, 800]))
        self.assertEqual(list(d), [0.0, 100.0, 200.0])
        self.assertTrue(np.isinf(FM._interval_distance(np.array([1]), np.array([2]), np.array([]), np.array([])))[0])

    def test_alternative_order(self):
        order = [r for r in FM.SENSITIVITY_ORDERS["paralogue before annotation"]]
        _, m = FM.primary(self.fired, order)
        self.assertEqual(m[7], "FM03")                      # FM01_MODEL cell with unique share 0.3 -> FM03 first
        _, m2 = FM.primary(self.fired, FM.SENSITIVITY_ORDERS["supported evidence only"])
        self.assertEqual(m2[6], "FM06")                     # no-model cell has no supported evidence

    def test_neg_ids_and_lowcall_definition(self):
        for col, bad in [("fish_id", np.nan), ("fish_id", ""), ("target_id", None), ("target_id", "  ")]:
            df = self.df.copy()
            df[col] = df[col].astype(object)
            df.loc[2, col] = bad
            with self.assertRaisesRegex(ValueError, "NaN or empty"):
                FM.classify(df)
        for col, v in [("found", 0.21), ("dosage", 0.36), ("found", np.nan)]:
            df = self.df.copy()
            df.loc[1, col] = v
            with self.assertRaisesRegex(ValueError, "low-call definition"):
                FM.classify(df)
        df = self.df.copy()
        df.loc[1, "found"], df.loc[2, "dosage"] = 0.2, 0.35          # rounded edge values are accepted (tolerance 0.0005)
        FM.classify(df)

    def test_recommendation_two_rankings_and_order_flag(self):
        cen = FM.census(self.per)
        nul, _ = FM.null(self.df, B=20)
        rec = FM.recommendation(cen, nul, order_dependent=True)
        self.assertEqual(len(rec), 2 * len(FM.MODES))
        self.assertEqual(int(rec.status.str.startswith("ranking=share").sum()), len(FM.MODES))
        self.assertEqual(int(rec.status.str.startswith("ranking=null_excess").sum()), len(FM.MODES))
        self.assertIn("ORDER_DEPENDENT", rec.status.iloc[0])
        self.assertEqual(int(rec.status.str.contains("ORDER_DEPENDENT").sum()), 1 + int(rec.status.iloc[1].startswith("ranking=share; rank 2; dominant")))

    def test_null_one_decimal(self):
        nul, ex = FM.null(self.df, B=20)
        for c in ("null_mean", "null_p95"):
            self.assertTrue(((nul[c] * 10).round(6) % 1 == 0).all())

    def test_no_home_path_in_defaults(self):
        for v in FM.DEFAULT_PATHS.values():
            self.assertNotIn("Users", v)
        self.assertEqual(FM.redact(FM.resolve("<MIRROR>/x.tsv")), "<MIRROR>/x.tsv")


if __name__ == "__main__":
    unittest.main()
