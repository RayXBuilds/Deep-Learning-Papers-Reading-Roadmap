import json
from pathlib import Path
import unittest

from memnn_support import evaluate, measure, ranking_loss


class SupportTests(unittest.TestCase):
    def test_margin_boundary_and_all_negatives(self):
        self.assertEqual(ranking_loss([2, 3, 0], 1), 0)
        self.assertEqual(ranking_loss([2, 2, 3], 0), 3)
        self.assertEqual(ranking_loss([2, 3, 0], 1, margin=2), 1)

    def test_correct_path_ignores_distractor(self):
        for room in ("east", "west"):
            row = evaluate([5, 1, 0, 0], room)
            self.assertEqual(row["path"], [1, 3])
            self.assertEqual(row["answer"], "east")

    def test_wrong_path_uses_predicted_prefix(self):
        same, moved = [evaluate([1, 4, 0, 0], room) for room in ("east", "west")]
        self.assertEqual(same["path"], [2, 4])
        self.assertEqual(moved["path"], [2, 4])
        self.assertEqual([same["answer"], moved["answer"]], ["east", "west"])
        self.assertEqual(moved["losses_with_gold_prefix"], [4, 0, 0])

    def test_record(self):
        report = measure()
        self.assertTrue(report["passed"])
        path = Path(__file__).parent / "results" / "memnn-support.json"
        self.assertEqual(report, json.loads(path.read_text(encoding="utf-8")))
