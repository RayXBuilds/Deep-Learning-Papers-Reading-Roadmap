import json
from pathlib import Path
import unittest

from ntm_write import measure, write


class NTMWriteTests(unittest.TestCase):
    def test_repeated_write_and_protected_channel(self):
        for run in measure()["runs"]:
            for i, weight in enumerate(run["weights"]):
                actual, protected = run["memory"][i]
                expected = 1 - (1 - weight) ** run["writes"]
                self.assertAlmostEqual(actual, expected, delta=1e-12)
                self.assertEqual(protected, [2, -3][i])

    def test_erase_and_add_are_separate(self):
        self.assertEqual(write([[4, 2]], [1], [0.5, 0], [-1, 3]), [[1, 5]])

    def test_saved_result(self):
        path = Path(__file__).parent / "results" / "ntm-write.json"
        self.assertEqual(json.loads(path.read_text()), measure())
