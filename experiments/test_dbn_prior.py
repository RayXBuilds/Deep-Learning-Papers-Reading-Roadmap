import json
import math
import unittest
from pathlib import Path

from dbn_prior import compare, measure


class PriorFitTests(unittest.TestCase):
    def test_bound_gain_and_marginal_likelihood(self):
        report = measure()
        gain = 0.65 * math.log(1.3) + 0.35 * math.log(0.7)
        for case, prior, marginal in (("initially_exact", 0.65, 0.59),
                                      ("uninformative", 0.35, 0.41)):
            before = report[case]["before"]
            after = report[case]["after"]
            self.assertEqual(after["prior_one"], prior)
            self.assertAlmostEqual(after["bound"] - before["bound"], gain, delta=2e-12)
            expected = 0.75 * math.log(marginal) + 0.25 * math.log(1 - marginal)
            self.assertAlmostEqual(after["log_likelihood"], expected, delta=1e-12)
            self.assertLessEqual(after["bound"], after["log_likelihood"])

    def test_tight_start_and_loose_counterexample(self):
        exact = compare((0.2, 0.8))
        self.assertEqual(exact["before"]["bound"], exact["before"]["log_likelihood"])
        self.assertGreater(exact["after"]["log_likelihood"], exact["before"]["log_likelihood"])
        loose = compare((0.35, 0.35))
        self.assertLess(loose["after"]["log_likelihood"], loose["before"]["log_likelihood"])
        neutral = compare((0.5, 0.5))
        self.assertEqual(neutral["before"], neutral["after"])

    def test_saved_report(self):
        path = Path(__file__).parent / "results/dbn-prior.json"
        self.assertEqual(json.loads(path.read_text()), measure())
