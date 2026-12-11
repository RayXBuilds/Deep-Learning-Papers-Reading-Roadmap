import json
import unittest
from fractions import Fraction
from pathlib import Path

from rcnn_labels import labels, measure


class RegionLabelsTests(unittest.TestCase):
    def test_nested_boxes(self):
        rows = measure()["rows"]
        self.assertEqual([r["fine_tune"] for r in rows], ["background"] * 4 + ["object"] * 6)
        self.assertEqual([r["svm"] for r in rows], ["negative"] * 2 + ["ignore"] * 7 + ["positive"])

    def test_proposal_origin(self):
        self.assertEqual(labels(Fraction(1), False), ("object", "ignore"))
        self.assertEqual(labels(Fraction(0), False), ("background", "negative"))

    def test_saved_report(self):
        path = Path(__file__).parent / "results/rcnn-labels.json"
        self.assertEqual(measure(), json.loads(path.read_text()))
