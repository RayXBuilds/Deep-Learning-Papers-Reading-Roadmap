import hashlib
import json
from math import cosh, exp, log
from pathlib import Path
import unittest

from matching_labels import classify, measure


class MatchingTests(unittest.TestCase):
    def test_balanced_support_and_threshold(self):
        for run in measure()["runs"]:
            b = run["b"]
            expected = exp(b) / (cosh(1) + exp(b))
            self.assertAlmostEqual(run["mass"]["B"], expected, delta=1e-12)
            self.assertEqual(run["nearest"], "A")
            self.assertEqual(run["prediction"] == "B", b > log(cosh(1)))

    def test_permutation_and_renaming(self):
        for run in measure()["runs"]:
            support = [("blue" if label == "B" else "red", vector)
                       for label, vector in reversed(run["support"])]
            actual = classify((1, 0), support)
            self.assertAlmostEqual(actual["mass"]["blue"], run["mass"]["B"])

    def test_saved_results(self):
        root = Path(__file__).parent
        saved = json.loads((root / "results/matching-labels.json").read_text())
        for name in ("matching_labels.py", "pointer_readout.py"):
            self.assertEqual(saved["source_sha256"][name],
                             hashlib.sha256((root / name).read_bytes()).hexdigest())
        for row, result in zip(saved["runs"], measure()["runs"], strict=True):
            self.assertEqual(row["prediction"], result["prediction"])
            self.assertAlmostEqual(row["mass"]["B"], result["mass"]["B"])
