import json
import unittest
from pathlib import Path

from momentum_lookahead import measure, trajectory


class MomentumLookaheadTests(unittest.TestCase):
    def test_position_recurrence(self):
        for case in measure()["cases"]:
            factor = 1 - case["curvature"] / 8
            for method, carry in (("classical", 0.75), ("nesterov", 0.75 * factor)):
                positions = case[method]
                self.assertEqual(positions[:2], [1, factor])
                for i in range(1, len(positions) - 1):
                    expected = factor * positions[i] + carry * (positions[i] - positions[i - 1])
                    self.assertAlmostEqual(positions[i + 1], expected, delta=1e-12)

    def test_exact_hit_and_overshoot(self):
        _, hit, overshoot = measure()["cases"]
        self.assertEqual(hit["classical"][2], -0.75)
        self.assertEqual(hit["nesterov"][1:], [0] * 8)
        self.assertEqual(overshoot["nesterov"][2], 13 / 16)
        self.assertGreater(abs(overshoot["nesterov"][-1]), 1)

    def test_zero_momentum(self):
        for lookahead in (False, True):
            positions = trajectory(4, lookahead=lookahead, momentum=0, learning_rate=0.125, steps=4)
            self.assertEqual(positions, [1, 0.5, 0.25, 0.125, 0.0625])

    def test_saved_report(self):
        path = Path(__file__).parent / "results/momentum-lookahead.json"
        self.assertEqual(json.loads(path.read_text()), measure())
