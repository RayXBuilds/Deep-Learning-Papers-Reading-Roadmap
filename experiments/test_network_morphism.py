import json
import unittest
from math import tanh
from pathlib import Path

from network_morphism import A, B, G, activate, child, matvec, measure, parent


class MorphismTests(unittest.TestCase):
    def test_product_on_basis(self):
        for x, expected in [([1, 0], [3, 1]), ([0, 1], [-1, 3])]:
            self.assertEqual(matvec(G, x), expected)
            self.assertEqual(matvec(B, matvec(A, x)), expected)

    def test_activation_direction_and_bounds(self):
        self.assertEqual(activate([-2, 0, 2], 1), [-2, 0, 2])
        self.assertAlmostEqual(activate([2], 0.25)[0], 0.5 + 0.75 * tanh(2))
        for a in (-0.1, 1.1):
            with self.assertRaises(ValueError):
                activate([0], a)

    def test_identity_preserves_outer_tanh(self):
        x = [0.25, -0.75]
        expected = [tanh(1.5), tanh(-2)]
        self.assertEqual(parent(x), expected)
        for scale in (1, 2):
            self.assertEqual(child(x, 1, scale), expected)

    def test_counterexample_and_zero(self):
        for scale in (1, 2):
            self.assertEqual(child([0, 0], 0, scale), [0, 0])
            actual = child([1, 0], 0, scale)[1]
            self.assertAlmostEqual(actual, tanh(tanh(scale) / scale))
        self.assertLess(child([1, 0], 0, 2)[1], child([1, 0], 0, 1)[1])

    def test_saved_measurements(self):
        report = measure()
        self.assertTrue(report["passed"])
        self.assertEqual(report["probe_count"], 25)
        path = Path(__file__).parent / "results" / "network-morphism.json"
        self.assertEqual(report, json.loads(path.read_text(encoding="utf-8")))
