import json
from pathlib import Path
import unittest

from style_gram import gram, losses, measure, sweep


class StyleGramTest(unittest.TestCase):
    def test_channels_and_uncentered_moments(self):
        # A constant channel has zero variance but positive Gram diagonal.
        self.assertEqual(gram([[2, 2, 2], [1, 0, 3]]), [[12, 8], [8, 10]])

    def test_hand_calculation_with_three_channels(self):
        target = [[1, 0], [1, 0], [2, 2]]
        moved = [[1, 0], [0, 1], [2, 2]]
        # Two symmetric off-diagonal changes of magnitude 1.
        self.assertEqual(losses(moved, target), (1, 2 / (4 * 9 * 4)))

    def test_shared_permutations_and_independent_cross_products(self):
        report = measure()
        for group in ("shared", "second_only"):
            self.assertEqual(len({tuple(r["order"]) for r in report[group]}), 24)
            for row in report[group]:
                dot = sum((k + 1) * (4 - p) for k, p in enumerate(row["order"]))
                expected = 20 if group == "shared" else dot
                self.assertEqual(row["cross_term"], expected)
                self.assertEqual(row["style"], (expected - 20)**2 / 128)

    def test_one_channel_change_can_be_invisible(self):
        # A spatially constant first channel makes the cross term order-independent.
        rows = sweep([[1, 1, 1], [1, 2, 3]], False)
        self.assertTrue(all(row["style"] == 0 for row in rows))
        self.assertTrue(any(row["content"] > 0 for row in rows))

    def test_report(self):
        report = measure()
        self.assertTrue(report["passed"])
        path = Path(__file__).parent / "results" / "style-gram.json"
        self.assertEqual(report, json.loads(path.read_text()))
