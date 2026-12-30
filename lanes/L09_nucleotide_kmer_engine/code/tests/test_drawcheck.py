import random
import unittest

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kweave_measure import drawcheck as D  # noqa: E402


def bh_pass(p, a):
    s = sorted(p); k = 0
    for i, x in enumerate(s, 1):
        if x <= a * i / len(s) * (1 + 1e-12):
            k = i
    return k


class T(unittest.TestCase):
    def test_the_state_equals_what_the_correction_does(self):
        rng = random.Random(1)
        for _ in range(3000):
            n, m, a, c = rng.choice([9, 19, 99, 199, 999, 1999, 19999]), rng.randint(1, 1200), rng.choice([.01, .05, .1]), rng.choice([1, 2])
            r, f = D.check(n, m, a, c), min(1., c / (n + 1.))
            one = bh_pass([f] + [1.] * (m - 1), a) >= 1
            self.assertEqual(r["state"] == "enough", one, (n, m, a, c))
            k = r["tests_needed_together"]
            if k <= m:
                self.assertGreaterEqual(bh_pass([f] * k + [1.] * (m - k), a), k)
            if 1 < k <= m + 1:
                self.assertEqual(bh_pass([f] * (k - 1) + [1.] * (m - k + 1), a), 0)
            self.assertEqual(D.check(r["draws_needed"], m, a, c)["state"], "enough")
            if r["draws_needed"] > 1:
                self.assertNotEqual(D.check(r["draws_needed"] - 1, m, a, c)["state"], "enough")

    def test_known_answers(self):
        self.assertEqual(D.check(999, 50)["state"], "enough")
        self.assertEqual(D.check(999, 51)["state"], "too_few_draws")
        self.assertEqual(D.check(999, 26, tail_count=2)["state"], "too_few_draws")
        self.assertEqual(D.check(999, 5000, corrected=False)["state"], "enough")
        self.assertEqual(D.check(10, 1)["state"], "too_few_draws")
        self.assertEqual(D.check([19999, 99], 100)["draws"], 99)
        self.assertIn("as few as 99", D.check([19999, 99], 100)["text"])
        r = D.check(99999, 1, distinct=10)
        self.assertEqual(r["state"], "too_few_arrangements")
        self.assertIn("More draws do not help", r["text"])
        for x in ((0, 5), (99, 0), ([], 4)):
            self.assertEqual(D.check(*x), dict(state="not_applicable", text=""))
        self.assertRaises(ValueError, D.check, 99, 5, 0)

    def test_warn_prints_only_when_needed(self):
        got = []
        self.assertEqual(D.warn(9999, 5, out=got.append), "")
        self.assertEqual(got, [])
        t = D.warn(99, 100, what="x", out=got.append)
        self.assertEqual(got, [t]); self.assertTrue(t.startswith("x: WARNING: too few random draws (99)"))


if __name__ == "__main__":
    unittest.main()
