import json
from pathlib import Path
import unittest

from yolo_cell import enumerate_cell, measure, scores, winner


class YoloCellTest(unittest.TestCase):
    def test_hand_calculation(self):
        shared = scores([1, 0.5], [[0.75, 0.25]], True)
        self.assertEqual(shared, [[0.75, 0.25], [0.375, 0.125]])
        control = scores([1, 0.5], [[0.75, 0.25], [0.25, 0.75]], False)
        self.assertEqual(control, [[0.75, 0.25], [0.125, 0.375]])

    def test_common_factor_across_classes(self):
        rows = scores([0.5, 0.75, 1], [[0.125, 0.25, 0.625]], True)
        for row in rows:
            self.assertEqual(row[1], 2 * row[0])
            self.assertEqual(row[2], 5 * row[0])

    def test_zero_tie_and_negative_scale(self):
        rows = scores([1, 0, -1], [[0.75, 0.25]], True)
        self.assertEqual(list(map(winner, rows)), ["A", "=", "B"])
        self.assertEqual(winner([0.5, 0.5]), "=")
        with self.assertRaises(ValueError):
            scores([1, 1], [[0.75, 0.25]], False)

    def test_mixed_predictions(self):
        self.assertEqual(enumerate_cell(2, True), {"AA": 9, "BB": 9})
        self.assertEqual(enumerate_cell(2, False)["AB"], 9)
        self.assertEqual(sum(enumerate_cell(3, False).values()), 216)
        self.assertNotIn("ABA", enumerate_cell(3, True))

    def test_report(self):
        report = measure()
        self.assertTrue(report["passed"])
        self.assertEqual([r["voc_outputs"] for r in report["cases"]], [1470, 1715])
        path = Path(__file__).parent / "results" / "yolo-cell.json"
        self.assertEqual(report, json.loads(path.read_text()))
