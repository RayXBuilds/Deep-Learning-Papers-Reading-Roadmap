import json
import unittest
from pathlib import Path

from deeplab_atrous import filter_signal, measure


class AtrousTests(unittest.TestCase):
    def test_odd_perturbation(self):
        cases = measure()["cases"]
        self.assertEqual(cases["original"]["dense"], [0, 2, -3, -2, 1])
        self.assertEqual(cases["perturbed"]["dense"], [0, -8, -3, 3, 1])
        for case in cases.values():
            self.assertEqual(case["even_only"], [0, -3, 1])
            self.assertEqual(case["odd_only"], case["dense"][1::2])

    def test_asymmetric_kernel_and_last_valid_start(self):
        self.assertEqual(filter_signal([1, 2, 3, 4, 5], [2, 3], 3), [14, 19])
        self.assertEqual(filter_signal([1, 2, 3], [2, 3], 3), [])

    def test_recorded_result(self):
        path = Path(__file__).parent / "results/deeplab-atrous.json"
        self.assertEqual(json.loads(path.read_text()), measure())
