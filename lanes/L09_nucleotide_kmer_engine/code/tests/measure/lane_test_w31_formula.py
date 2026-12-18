"""Tests of WL58 W3.1: kweave11.formula error messages (F3) and unchanged results against kweave10."""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from kweave_measure import formula as F10   # noqa: E402
from kweave_measure import formula as F   # noqa: E402


class TestMessages(unittest.TestCase):
    def msg(self, f):
        with self.assertRaises(F.FormulaError) as e:
            F.parse(f)
        return str(e.exception)

    def test_missing_level(self):
        m = self.msg("dosage ~ group")
        self.assertIn("needs '@<object level>'", m)
        self.assertNotIn("takes no level", m)
        self.assertIn("supported", m)
        self.assertIn("needs '@<object level>'", self.msg("composition ~ family"))

    def test_total_with_level(self):
        m = self.msg("total@OG ~ group")
        self.assertIn("takes no level", m)
        self.assertNotIn("needs", m)

    def test_unknown_level(self):
        self.assertIn("unknown object level 'residue'", self.msg("dosage@residue ~ group"))

    def test_same_results_as_kweave10(self):
        rng = np.random.default_rng(2)
        X = rng.gamma(3, 0.4, size=(18, 4))
        fam = np.repeat([f"F{i}" for i in range(6)], 3)
        grp = np.array(["lower"] * 9 + ["upper"] * 9)
        fish = np.array([f"CGA{i:03d}" for i in range(18)])
        layers = [("copy", np.eye(4, dtype=bool), [f"c{i}" for i in range(4)])]
        a, b = F.ClusterGraph("x", X, fish, fam, grp, layers), F10.ClusterGraph("x", X, fish, fam, grp, layers)
        for f in ("~ cluster / group / copy", "dosage@copy ~ group + family", "total ~ family + group", "composition@copy ~ family"):
            self.assertTrue(F.evaluate(f, a).equals(F10.evaluate(f, b)), f)
        for bad in ("~ cluster / diplotype", "dosage@copy ~ group * family", "dosage ~ group"):
            with self.assertRaises(F.FormulaError):
                F.parse(bad)
            with self.assertRaises(F10.FormulaError):
                F10.parse(bad)


if __name__ == "__main__":
    unittest.main()
