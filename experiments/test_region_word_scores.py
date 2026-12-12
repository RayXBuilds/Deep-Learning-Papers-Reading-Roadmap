import json
import unittest
from pathlib import Path

from region_word_scores import measure, scores


class RegionWordTests(unittest.TestCase):
    def test_hand_calculated_totals(self):
        cases = measure()["cases"]
        for name, expected in [("separate", (7, 7)), ("shared", (4, 4)),
                               ("shared_duplicate", (4, 8)), ("negative", (-3, 0))]:
            self.assertEqual((cases[name]["max_sum"], cases[name]["positive_sum"]), expected)

    def test_duplicate_invariance(self):
        matrix = [[1, 5, -4], [7, -2, -3]]
        for row in matrix:
            self.assertEqual(scores(matrix + [row])["word_maxima"], [7, 5, -3])

    def test_saved_results(self):
        path = Path(__file__).parent / "results/region-word-scores.json"
        self.assertEqual(json.loads(path.read_text()), measure())
