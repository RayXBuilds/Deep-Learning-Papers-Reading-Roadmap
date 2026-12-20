import json
from math import log
from pathlib import Path
import unittest

from trpo_occupancy import bernoulli_kl, compare, measure, value


class OccupancyTests(unittest.TestCase):
    def test_kl_direction_and_old_state_weights(self):
        # With p=1/4 and gamma=1/2, rare has normalized mass 1/12.
        row = compare((0.25, 0.5), (0.25, 0.75), 0.5)
        rare = log(4 / 3) / 2
        self.assertAlmostEqual(row["mean_kl"], rare / 12)
        self.assertAlmostEqual(row["max_kl"], rare)
        self.assertNotAlmostEqual(bernoulli_kl(0.75, 0.5), rare)

    def test_discounted_rollout(self):
        # Sum 200 cycles directly, independently of the geometric closed form.
        for p, q in [(0.001, 0.9), (0.01, 0.2)]:
            reward = sum(0.9 ** (2 * t + 1) * p * (2 * q - 1) for t in range(200))
            self.assertAlmostEqual(value((p, q), 0.9), reward, places=12)

    def test_surrogate_is_sum_of_two_single_changes(self):
        row = compare((0.001, 0.9), (0.01, 0.2), 0.9)
        self.assertAlmostEqual(row["surrogate_change"], 0.0058 * 90 / 19)
        self.assertAlmostEqual(row["return_change"], -0.0068 * 90 / 19)
        self.assertAlmostEqual(row["interaction"], -0.0126 * 90 / 19)

    def test_boundaries(self):
        with self.assertRaises(ValueError):
            bernoulli_kl(0.9, 0)
        with self.assertRaises(ValueError):
            compare((0.5, 0.5), (0.2, 0.6), 1)
        row = compare((0.5, 0.5), (0.5, 0.2), 0)
        self.assertEqual(row["return_change"], 0)
        self.assertEqual(row["mean_kl"], 0)

    def test_record(self):
        report = measure()
        self.assertTrue(report["passed"])
        path = Path(__file__).parent / "results" / "trpo-occupancy.json"
        self.assertEqual(report, json.loads(path.read_text(encoding="utf-8")))
