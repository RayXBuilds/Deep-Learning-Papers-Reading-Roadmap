import json
from math import exp
from pathlib import Path
import unittest

from actor_mimic import encode, fit, measure, policy


class ActorMimicTests(unittest.TestCase):
    def test_offset_does_not_change_policy(self):
        for q in ([3, -1], [1, -3], [2, -2]):
            self.assertAlmostEqual(policy(q)[0], 1 / (1 + exp(-4)))

    def test_collision(self):
        for x in (-2, 2):
            self.assertEqual(encode([x, 1], "x_only"), encode([x, -1], "x_only"))
            self.assertNotEqual(encode([x, 1], "mixed"), encode([x, -1], "mixed"))

    def test_nonorthogonal_fit_and_singular_case(self):
        self.assertEqual(fit([[1, 2], [2, 3], [0, 1]], [0, 1, -1]), [2, -1])
        with self.assertRaises(ValueError):
            fit([[1, 2], [2, 4]], [0, 1])

    def test_held_out_predictions(self):
        report = measure()
        self.assertTrue(report["passed"])
        self.assertTrue(all(p not in report["train"] for p in report["test"]))
        mixed = report["cases"]["mixed"]
        self.assertEqual(mixed["decoder"], [[0.5, 0.5], [0.5, -0.5]])
        self.assertEqual(mixed["test_predictions"], report["test"])
        self.assertEqual(report["cases"]["x_only"]["decoder"], [[1, 0], [0, 0]])
        path = Path(__file__).parent / "results" / "actor-mimic.json"
        self.assertEqual(report, json.loads(path.read_text(encoding="utf-8")))
