import json
import math
from pathlib import Path
import unittest

from rlntm_gradient import measure, moments, trajectories


def expected_reward(logit):
    rows = trajectories(1 / (1 + math.exp(-logit)))
    return sum(row["probability"] * sum(row["rewards"]) for row in rows)


class TapeGradientTests(unittest.TestCase):
    def test_four_paths(self):
        rows = list(trajectories(0.25))
        self.assertEqual([r["probability"] for r in rows], [9/16, 3/16, 3/16, 1/16])
        self.assertEqual([r["rewards"] for r in rows], [[0, 0], [0, 0], [1, 0], [1, 1]])

    def test_exact_expectation_by_finite_difference(self):
        h = 1e-5
        for logit in (-1.5, 0, 1):
            numerical = (expected_reward(logit + h) - expected_reward(logit - h)) / (2 * h)
            rows = list(trajectories(1 / (1 + math.exp(-logit))))
            for name in ("full", "future", "history"):
                self.assertAlmostEqual(moments(rows, name)["mean"], numerical, delta=1e-9)

    def test_using_current_reward_removes_second_score(self):
        for p in (0.25, 0.5, 0.75):
            rows = list(trajectories(p))
            lost = moments(rows, "history")["mean"] - moments(rows, "leaked")["mean"]
            self.assertAlmostEqual(lost, p**2 * (1 - p))

    def test_saved_report(self):
        report = measure()
        self.assertTrue(report["passed"])
        self.assertEqual(report["moments"]["history"], {"mean": 0.5, "variance": 3/64})
        self.assertEqual(report["moments"]["leaked"], {"mean": 0.375, "variance": 1/32})
        path = Path(__file__).parent / "results" / "rlntm-gradient.json"
        self.assertEqual(report, json.loads(path.read_text(encoding="utf-8")))
