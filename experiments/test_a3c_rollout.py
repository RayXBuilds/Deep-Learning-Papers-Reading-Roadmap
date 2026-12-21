import json
from math import exp, log
from pathlib import Path
import unittest

from a3c_rollout import actor_terms, measure, targets


class RolloutTests(unittest.TestCase):
    def test_matches_forward_sum(self):
        rewards, gamma = [2, -1, 0, 3], 0.8
        for terminal in (False, True):
            sequence = rewards + [0 if terminal else -2]
            expected = [sum(r * gamma**k for k, r in enumerate(sequence[i:]))
                        for i in range(len(rewards))]
            actual = targets(rewards, gamma, -2, terminal=terminal)
            for x, y in zip(expected, actual, strict=True):
                self.assertAlmostEqual(x, y, places=12)

    def test_terminal_ignores_value_and_zero_discount_ignores_future(self):
        self.assertEqual(targets([2], 0.9, 100, terminal=True), [2])
        self.assertEqual(targets([2], 0.9, 100, terminal=False), [92])
        self.assertEqual(targets([2, 1], 0, 100, terminal=False), [2, 1])

    def test_policy_gradient_by_finite_difference(self):
        z, h = log(3), 1e-5
        def objective(t):
            return -1.5 * (-log(1 + exp(-t)))
        numerical = (objective(z + h) - objective(z - h)) / (2 * h)
        grad = actor_terms([0.5], [2], [0.75])["logit_gradients"][0]
        self.assertAlmostEqual(grad, numerical, places=9)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            targets([], 0.5, 1, terminal=False)
        with self.assertRaises(ValueError):
            actor_terms([1], [1], [])

    def test_record_and_hand_calculation(self):
        report = measure()
        self.assertTrue(report["passed"])
        self.assertEqual(report["target_gaps"], [0.5, 1, 2])
        self.assertEqual(report["cases"]["rollout_limit"]["targets"], [1, 2, 2])
        self.assertEqual(report["cases"]["one_step"]["targets"], [0.625, 1.5, 2])
        self.assertEqual(report["cases"]["terminal"]["logit_gradients"], [-0.1875, -0.125, -0.5])
        path = Path(__file__).parent / "results" / "a3c-rollout.json"
        self.assertEqual(report, json.loads(path.read_text(encoding="utf-8")))
