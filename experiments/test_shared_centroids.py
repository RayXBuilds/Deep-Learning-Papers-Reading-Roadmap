import json
from pathlib import Path
import unittest

from shared_centroids import gradients, measure, predict


class SharedCentroidTests(unittest.TestCase):
    def test_mask_is_not_an_index(self):
        for ignored in (0, 100, -500):
            inputs = [1, ignored, 2, -1]
            indices = [1, None, 0, 1]
            self.assertEqual(predict(inputs, indices, [3, 4]), 6)
            self.assertEqual(gradients(inputs, indices, [3, 4], 5), [[2], [1, -1]])

    def test_mismatched_shape(self):
        with self.assertRaises(ValueError):
            predict([1], [0, 0], [3])

    def test_hand_computed_step(self):
        row = measure()["cases"]["unequal_counts"]
        self.assertEqual(row["sum"]["gradient"], [3, 1])
        self.assertEqual(row["sum"]["updated"], [0.625, -2.125])
        self.assertEqual(row["sum"]["loss"], 1 / 32)
        self.assertEqual(row["mean"]["loss"], 1 / 8)

    def test_cancellation_and_record(self):
        report = measure()
        self.assertTrue(report["passed"])
        row = report["cases"]["cancellation"]
        self.assertEqual(row["contributions"], [[-4, 2, 2], [-2]])
        self.assertEqual(row["sum"]["updated"], [1, -1.75])
        path = Path(__file__).parent / "results" / "shared-centroids.json"
        self.assertEqual(report, json.loads(path.read_text(encoding="utf-8")))
