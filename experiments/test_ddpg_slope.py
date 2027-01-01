import json
from pathlib import Path
import unittest

from ddpg_slope import critic, measure, reward, slope, step


class DdpgSlopeTest(unittest.TestCase):
    def test_terminal_labels(self):
        for k in (-1, 0, 1, 2):
            self.assertEqual([critic(x, k) for x in (-1, 0, 1)], [-2.25, -0.25, -0.25])

    def test_gradient(self):
        h = 1e-5
        for k in (0, 1, 2):
            for x in (-0.75, 0, 0.5):
                numeric = (critic(x+h, k) - critic(x-h, k)) / (2*h)
                self.assertAlmostEqual(slope(x, k), numeric, delta=1e-8)

    def test_wrong_direction(self):
        row = step(2, [-1, 0, 1])
        self.assertEqual(row["next_action"], -0.25)
        self.assertLess(reward(-0.25), reward(0))
        self.assertGreater(critic(-0.25, 2), critic(0, 2))
        self.assertEqual(step(2, [-1, 0, 1, 0.5])["replay_mse"], 0.140625)

    def test_record(self):
        report = measure()
        self.assertTrue(report["passed"])
        path = Path(__file__).parent / "results" / "ddpg-slope.json"
        self.assertEqual(report, json.loads(path.read_text()))
