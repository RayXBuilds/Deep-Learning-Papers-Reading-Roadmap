import json
from pathlib import Path
import unittest

from fire_budget import architecture, fire, measure


class FireBudgetTest(unittest.TestCase):
    def test_table_one_unpruned(self):
        expected = dict(conv1=14208, fire2=11920, fire3=12432, fire4=45344,
                        fire5=49440, fire6=104880, fire7=111024, fire8=188992,
                        fire9=197184, conv10=513000)
        actual = {key: row["parameters"] for key, row in architecture().items()}
        self.assertEqual(actual, expected)

    def test_asymmetric_branches(self):
        # 2 squeeze filters on 3 inputs, 1 pointwise and 4 spatial filters.
        self.assertEqual(fire(5, 3, 2, 1, 4),
                         dict(side=5, weights=80, biases=7, parameters=87, macs=2000))
        with self.assertRaises(ValueError):
            fire(5, 3, 0, 1, 4)

    def test_savings_boundary(self):
        for width in range(1, 129):
            row = fire(55, 96, width, 64, 64)
            self.assertEqual(row["parameters"] < 61568, width <= 83)
            self.assertEqual(row["parameters"], 737 * width + 128)

    def test_spatial_reuse(self):
        for size in (1, 13, 27, 55):
            row = fire(size, 96, 16, 64, 64)
            self.assertEqual(row["macs"], 11776 * size**2)
            self.assertEqual(row["parameters"], 11920)

    def test_report(self):
        report = measure()
        self.assertTrue(report["passed"])
        self.assertEqual(report["fp32_bytes"], 4993696)
        self.assertEqual(report["dense_conv_macs"], 832667936)
        path = Path(__file__).parent / "results" / "fire-budget.json"
        self.assertEqual(report, json.loads(path.read_text()))
