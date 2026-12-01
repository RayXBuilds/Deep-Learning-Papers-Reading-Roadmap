import hashlib
import json
from math import log
from pathlib import Path
import unittest

from memory_hops import measure, read


class MemoryHopTests(unittest.TestCase):
    def test_odds_follow_read_strength(self):
        for run in measure()["runs"]:
            p, q = run["second_weights"]
            self.assertAlmostEqual(run["first_weights"][1], 0.25)
            self.assertAlmostEqual(q / p, 3 ** (0.75 * run["strength"] - 1))
            self.assertEqual(q > p, run["strength"] > 4 / 3)

    def test_equal_keys_average_values(self):
        weights, output = read((log(3), 0), [(1, 0), (1, 0)], [(0, 2), (4, 0)])
        self.assertEqual(weights, [0.5, 0.5])
        self.assertEqual(output, [2, 1])

    def test_saved_measurements_and_sources(self):
        root = Path(__file__).parent
        stored = json.loads((root / "results/memory-hops.json").read_text())
        for name, digest in stored.pop("source_sha256").items():
            self.assertEqual(hashlib.sha256((root / name).read_bytes()).hexdigest(), digest)
        self.assertEqual(stored["keys"], [list(key) for key in measure()["keys"]])
        for actual, expected in zip(measure()["runs"], stored["runs"], strict=True):
            self.assertEqual(actual["strength"], expected["strength"])
            for a, b in zip(actual["second_weights"], expected["second_weights"], strict=True):
                self.assertAlmostEqual(a, b)
