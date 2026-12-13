import json
import unittest
from pathlib import Path

from fcn_windows import compare, measure


class WindowTests(unittest.TestCase):
    def test_hand_calculation(self):
        result = measure()
        for key in ("crop_scores", "dense_scores"):
            self.assertEqual(result[key], [-9, 15, -6, 1, 12])
        self.assertEqual(result["crop_feature_evaluations"], 15)
        self.assertEqual(result["shared_feature_evaluations"], 7)

    def test_one_window(self):
        result = compare([1, 1, 1, 1])
        self.assertEqual(result["crop_scores"], [1])
        self.assertEqual(result["dense_scores"], [1])
        self.assertEqual(result["crop_feature_evaluations"], result["shared_feature_evaluations"])

    def test_saved_report(self):
        path = Path(__file__).parent / "results/fcn-windows.json"
        self.assertEqual(json.loads(path.read_text()), measure())
