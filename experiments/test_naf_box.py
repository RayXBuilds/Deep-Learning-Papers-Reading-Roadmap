import json
from pathlib import Path
import unittest

from naf_box import measure, score, sweep


class NafBoxTest(unittest.TestCase):
    def test_expanded_precision(self):
        # L L^T has diagonal (1, 1+c^2). L^T L swaps these coefficients.
        for c in (-2, 0, 1):
            for x, y in ((1, 0), (0, 1), (0.25, -0.5)):
                cost = x*x + 2*c*x*y + (1+c*c)*y*y
                self.assertEqual(score((x, y), (0, 0), c), 2 - cost/2)

    def test_feasible_corner(self):
        row = sweep((-1, 1), 2)
        self.assertEqual(row["grid_best"], [-1, 1])
        self.assertEqual(row["grid_q"], 2)

    def test_reverse_coupling(self):
        for c in (-1, 0, 1):
            for n in (4, 16, 32):
                row = sweep((1.5, 0), c, n)
                self.assertEqual(row["grid_best"], [1, c/4])
                self.assertEqual(row["grid_q"] - row["clipped_q"], c*c/16)

    def test_coarse_grid_can_miss_the_peak(self):
        row = sweep((1.5, 0), 1, 2)
        self.assertEqual(row["maximizers"], 2)
        self.assertLess(row["grid_q"], 31/16)

    def test_record(self):
        report = measure()
        self.assertTrue(report["passed"])
        path = Path(__file__).parent / "results" / "naf-box.json"
        self.assertEqual(report, json.loads(path.read_text()))
