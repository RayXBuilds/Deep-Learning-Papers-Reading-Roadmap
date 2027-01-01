from fractions import Fraction
import json
from pathlib import Path
import unittest

from pixelrnn_masks import dependencies, joint_mass, layer, measure, stack


class PixelMasksTest(unittest.TestCase):
    def test_center_and_row_boundary(self):
        # G of the top-right pixel. The next row starts to the left.
        x = [0] * 12
        x[4] = 1
        self.assertEqual(layer(x, "A"), [0] * 5 + [1] * 7)
        self.assertEqual(layer(x, "B"), [0] * 4 + [1] * 8)
        with self.assertRaises(ValueError):
            layer(x, "C")

    def test_strict_prefix(self):
        self.assertEqual(dependencies("AB"), [list(range(k)) for k in range(12)])
        self.assertEqual(dependencies("AA"), [list(range(k-1)) for k in range(12)])
        self.assertEqual(dependencies("BB"), [list(range(k+1)) for k in range(12)])

    def test_direct_two_layer_sum(self):
        x = [1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 1]
        for k, actual in enumerate(stack(x, "AB")):
            self.assertEqual(actual, sum((k-j) * x[j] for j in range(k)))

    def test_one_bit_leak(self):
        self.assertEqual(joint_mass([[]]), 1)
        self.assertEqual(joint_mass([[0]]), Fraction(3, 2))

    def test_full_report(self):
        result = measure()
        self.assertTrue(result["passed"])
        expected = 3 - 2 * Fraction(3, 4)**12
        self.assertEqual(Fraction(result["cases"]["BB"]["mass"]), expected)
        path = Path(__file__).parent / "results" / "pixelrnn-masks.json"
        self.assertEqual(result, json.loads(path.read_text()))
